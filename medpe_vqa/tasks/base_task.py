"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import logging
import math
import os

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
from medpe_vqa.common.dist_utils import get_rank, get_world_size, is_main_process, is_dist_avail_and_initialized
from medpe_vqa.common.logger import MetricLogger, SmoothedValue
from medpe_vqa.common.registry import registry
from medpe_vqa.datasets.data_utils import prepare_sample
from medpe_vqa.common.utils import now
import wandb

class BaseTask:
    def __init__(self, **kwargs):
        super().__init__()

        self.inst_id_key = "instance_id"
        self.cfg = ""

    @classmethod
    def setup_task(cls, **kwargs):
        return cls()

    def build_model(self, cfg):
        self.cfg = cfg
        model_config = cfg.model_cfg

        model_cls = registry.get_model_class(model_config.arch)
        return model_cls.from_config(model_config)

    def build_datasets(self, cfg):
        """
        Build a dictionary of datasets, keyed by split 'train', 'valid', 'test'.
        Download dataset and annotations automatically if not exist.

        Args:
            cfg (common.config.Config): _description_

        Returns:
            dict: Dictionary of torch.utils.data.Dataset objects by split.
        """

        datasets = dict()

        datasets_config = cfg.datasets_cfg

        assert len(datasets_config) > 0, "At least one dataset has to be specified."

        for name in datasets_config:
            dataset_config = datasets_config[name]

            builder = registry.get_builder_class(name)(dataset_config)
            dataset = builder.build_datasets()

            dataset['train'].name = name
            if 'sample_ratio' in dataset_config:
                dataset['train'].sample_ratio = dataset_config.sample_ratio

            datasets[name] = dataset

        return datasets

    def train_step(self, model, samples):
        loss = model(samples)["loss"]
        return loss

    def valid_step(self, model, samples):
        raise NotImplementedError

    def before_evaluation(self, model, dataset, **kwargs):
        model.before_evaluation(dataset=dataset, task_type=type(self))

    def after_evaluation(self, **kwargs):
        pass

    def inference_step(self):
        raise NotImplementedError

    def evaluation(self, model, data_loader, cuda_enabled=True):
        metric_logger = MetricLogger(delimiter="  ")
        header = "Evaluation"
        # TODO make it configurable
        print_freq = 10

        results = []

        for samples in metric_logger.log_every(data_loader, print_freq, header):
            samples = prepare_sample(samples, cuda_enabled=cuda_enabled)

            eval_output = self.valid_step(model=model, samples=samples)
            results.extend(eval_output)

        if is_dist_avail_and_initialized():
            dist.barrier()

        return results

    def train_epoch(
        self,
        epoch,
        model,
        data_loader,
        optimizer,
        lr_scheduler,
        scaler=None,
        cuda_enabled=False,
        log_freq=50,
        accum_grad_iters=1,
    ):
        return self._train_inner_loop(
            epoch=epoch,
            iters_per_epoch=lr_scheduler.iters_per_epoch,
            model=model,
            data_loader=data_loader,
            optimizer=optimizer,
            scaler=scaler,
            lr_scheduler=lr_scheduler,
            log_freq=log_freq,
            cuda_enabled=cuda_enabled,
            accum_grad_iters=accum_grad_iters,
        )

    def close_tb_writer(self):
        """关闭 TensorBoard writer（训练结束时调用）。"""
        if hasattr(self, '_tb_writer') and self._tb_writer is not None:
            self._tb_writer.close()
            if hasattr(self, '_tb_log_dir'):
                print(f"Tensorboard logs saved. View with: tensorboard --logdir={self._tb_log_dir}")
            self._tb_writer = None

    def train_iters(
        self,
        epoch,
        start_iters,
        iters_per_inner_epoch,
        model,
        data_loader,
        optimizer,
        lr_scheduler,
        scaler=None,
        cuda_enabled=False,
        log_freq=50,
        accum_grad_iters=1,
    ):
        return self._train_inner_loop(
            epoch=epoch,
            start_iters=start_iters,
            iters_per_epoch=iters_per_inner_epoch,
            model=model,
            data_loader=data_loader,
            optimizer=optimizer,
            scaler=scaler,
            lr_scheduler=lr_scheduler,
            log_freq=log_freq,
            cuda_enabled=cuda_enabled,
            accum_grad_iters=accum_grad_iters,
        )

    def _train_inner_loop(
        self,
        epoch,
        iters_per_epoch,
        model,
        data_loader,
        optimizer,
        lr_scheduler,
        scaler=None,
        start_iters=None,
        log_freq=50,
        cuda_enabled=False,
        accum_grad_iters=1,
    ):
        """
        An inner training loop compatible with both epoch-based and iter-based training.

        When using epoch-based, training stops after one epoch; when using iter-based,
        training stops after #iters_per_epoch iterations.
        """
        use_amp = scaler is not None

        if not hasattr(data_loader, "__next__"):
            # convert to iterator if not already
            data_loader = iter(data_loader)

        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.6f}"))
        metric_logger.add_meter("loss", SmoothedValue(window_size=1, fmt="{value:.4f}"))

        # 梯度监控开关：在 run 配置中设置 gradient_monitoring=True 启用
        enable_grad_monitoring = (
            hasattr(self, 'cfg') and
            getattr(self.cfg.run_cfg, 'gradient_monitoring', False)
        )
        # 整个训练阶段共用一个 TensorBoard writer（避免每 epoch 创建新目录）
        if enable_grad_monitoring and is_main_process():
            if not hasattr(self, '_tb_writer') or self._tb_writer is None:
                tb_log_dir = f"runs/gradient_monitoring_{now()}"
                self._tb_writer = SummaryWriter(tb_log_dir)
                self._tb_log_dir = tb_log_dir
                print(f"Tensorboard logging to: {tb_log_dir}")
            writer = self._tb_writer
        else:
            writer = None

        # if iter-based runner, schedule lr based on inner epoch.
        logging.info(
            "Start training epoch {}, {} iters per inner epoch.".format(
                epoch, iters_per_epoch
            )
        )
        header = "Train: data epoch: [{}]".format(epoch)
        if start_iters is None:
            # epoch-based runner
            inner_epoch = epoch
        else:
            # In iter-based runner, we schedule the learning rate based on iterations.
            inner_epoch = start_iters // iters_per_epoch
            header = header + "; inner epoch [{}]".format(inner_epoch)

        for i in metric_logger.log_every(range(iters_per_epoch), log_freq, header):
            # if using iter-based runner, we stop after iters_per_epoch iterations.
            if i >= iters_per_epoch:
                break

            samples = next(data_loader)

            samples = prepare_sample(samples, cuda_enabled=cuda_enabled)
            samples.update(
                {
                    "epoch": inner_epoch,
                    "num_iters_per_epoch": iters_per_epoch,
                    "iters": i,
                }
            )

            lr_scheduler.step(cur_epoch=inner_epoch, cur_step=i)

            with torch.amp.autocast('cuda', enabled=use_amp):
                loss = self.train_step(model=model, samples=samples)
                
            # Check for NaN loss and skip this batch if detected
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: NaN/Inf loss detected at step {i}, skipping this batch")
                optimizer.zero_grad()
                # 清理GPU缓存，防止内存泄漏
                torch.cuda.empty_cache()
                # 记录一个虚拟的loss值，避免metric_logger的count为0
                metric_logger.update(loss=float('inf'))
                metric_logger.update(lr=optimizer.param_groups[0]["lr"])
                continue

            # after_train_step()
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # update gradients every accum_grad_iters iterations
            if (i + 1) % accum_grad_iters == 0:
                # Add gradient clipping to prevent gradient explosion
                if use_amp:
                    scaler.unscale_(optimizer)
                    # 详细梯度监控（仅在 gradient_monitoring=True 时启用）
                    if enable_grad_monitoring:
                        total_norm, grad_stats = self._monitor_gradients(model, writer, i + start_iters if start_iters else i)
                    else:
                        total_norm = self._compute_grad_norm(model)

                    if math.isnan(total_norm) or math.isinf(total_norm):
                        print(f"Warning: NaN/Inf gradient norm detected at step {i}, skipping optimizer step")
                        if writer:
                            writer.add_scalar('gradient/nan_inf_detected', 1, i + start_iters if start_iters else i)
                        optimizer.zero_grad()
                        scaler.update()  # 重要：重置scaler状态
                        torch.cuda.empty_cache()
                        continue
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    # 详细梯度监控（仅在 gradient_monitoring=True 时启用）
                    if enable_grad_monitoring:
                        total_norm, grad_stats = self._monitor_gradients(model, writer, i + start_iters if start_iters else i)
                    else:
                        total_norm = self._compute_grad_norm(model)

                    if math.isnan(total_norm) or math.isinf(total_norm):
                        print(f"Warning: NaN/Inf gradient norm detected at step {i}, skipping optimizer step")
                        if writer:
                            writer.add_scalar('gradient/nan_inf_detected', 1, i + start_iters if start_iters else i)
                        optimizer.zero_grad()
                        torch.cuda.empty_cache()
                        continue
                    optimizer.step()
                optimizer.zero_grad()
                # if self.cfg.run_cfg.wandb_log:
                #     wandb.log({"epoch": inner_epoch, "loss": loss})
            metric_logger.update(loss=loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])
            
            # 记录loss和learning rate到tensorboard
            if writer and is_main_process():
                writer.add_scalar('training/loss', loss.item(), i + start_iters if start_iters else i)
                writer.add_scalar('training/learning_rate', optimizer.param_groups[0]["lr"], i + start_iters if start_iters else i)

        # after train_epoch()
        # gather the stats from all processes
        metric_logger.synchronize_between_processes()
        logging.info("Averaged stats: " + str(metric_logger.global_avg()))
        
        # TensorBoard writer 在训练结束时统一关闭（不每 epoch 关闭）
        # 由外部调用 close_tb_writer() 或在 __del__ 中清理
        
        return {
            k: "{:.3f}".format(meter.global_avg)
            for k, meter in metric_logger.meters.items()
        }

    def _compute_grad_norm(self, model):
        """轻量级梯度范数计算（仅用于 NaN/Inf 检测，不做详细统计）。"""
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        return total_norm ** 0.5

    def _monitor_gradients(self, model, writer, step):
        """详细监控和记录梯度信息到tensorboard"""
        total_norm = 0
        lora_norm = 0
        non_lora_norm = 0
        max_grad = 0
        min_grad = float('inf')
        
        lora_count = 0
        non_lora_count = 0
        
        # 按组件分类统计
        component_stats = {
            'visual_encoder': {'norm': 0, 'count': 0},
            'pe_projection': {'norm': 0, 'count': 0},  # PE到Q-Former的投影层
            'qformer': {'norm': 0, 'count': 0}, 
            'llama_proj': {'norm': 0, 'count': 0},
            'llama_model': {'norm': 0, 'count': 0},
            'other': {'norm': 0, 'count': 0}
        }
        
        grad_stats = {
            'layer_norms': {},
            'param_types': {},
            'components': component_stats
        }
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2).item()
                total_norm += param_norm ** 2
                
                # 统计最大最小梯度
                max_grad = max(max_grad, param_norm)
                min_grad = min(min_grad, param_norm)
                
                # 分类统计LoRA和非LoRA参数
                # LoRA参数包括: lora_adapter, out_proj.A.weight, out_proj.B.weight
                is_lora = ('lora_adapter' in name or 
                          ('.A.weight' in name and 'out_proj' in name) or 
                          ('.B.weight' in name and 'out_proj' in name))
                
                # 调试：打印LoRA检测结果
                if step == 0 and ('out_proj.A.weight' in name or 'lora_adapter' in name):
                    print(f"  LoRA检测: {name} -> is_lora={is_lora}")
                
                if is_lora:
                    lora_norm += param_norm ** 2
                    lora_count += 1
                    grad_stats['param_types'][f'lora/{name}'] = param_norm
                else:
                    non_lora_norm += param_norm ** 2
                    non_lora_count += 1
                
                # 按组件分类统计
                component_name = 'other'  # 默认分类
                if 'visual_encoder' in name:
                    component_name = 'visual_encoder'
                elif 'pe_projection' in name:
                    component_name = 'pe_projection'
                elif 'qformer' in name.lower() or 'Qformer' in name:
                    component_name = 'qformer'
                elif 'llama_proj' in name:
                    component_name = 'llama_proj'
                elif 'llama_model' in name:
                    component_name = 'llama_model'
                
                component_stats[component_name]['norm'] += param_norm ** 2
                component_stats[component_name]['count'] += 1
                
                # 按层统计
                layer_name = name.split('.')[0] if '.' in name else name
                if layer_name not in grad_stats['layer_norms']:
                    grad_stats['layer_norms'][layer_name] = []
                grad_stats['layer_norms'][layer_name].append(param_norm)
        
        total_norm = total_norm ** 0.5
        lora_norm = lora_norm ** 0.5
        non_lora_norm = non_lora_norm ** 0.5
        
        # 计算各组件的梯度范数
        for comp_name, comp_data in component_stats.items():
            comp_data['norm'] = comp_data['norm'] ** 0.5
        
        # 记录到tensorboard
        if writer and is_main_process():
            writer.add_scalar('gradient/total_norm', total_norm, step)
            writer.add_scalar('gradient/lora_norm', lora_norm, step)
            writer.add_scalar('gradient/non_lora_norm', non_lora_norm, step)
            writer.add_scalar('gradient/max_param_grad', max_grad, step)
            writer.add_scalar('gradient/min_param_grad', min_grad, step)
            writer.add_scalar('gradient/lora_param_count', lora_count, step)
            writer.add_scalar('gradient/non_lora_param_count', non_lora_count, step)
            
            # 记录各组件梯度统计
            for comp_name, comp_data in component_stats.items():
                if comp_data['count'] > 0:  # 只记录有参数的组件
                    writer.add_scalar(f'gradient/component_norm/{comp_name}', comp_data['norm'], step)
                    writer.add_scalar(f'gradient/component_count/{comp_name}', comp_data['count'], step)
            
            # 记录层级梯度统计
            for layer_name, norms in grad_stats['layer_norms'].items():
                avg_norm = sum(norms) / len(norms)
                max_norm = max(norms)
                writer.add_scalar(f'gradient/layer_avg/{layer_name}', avg_norm, step)
                writer.add_scalar(f'gradient/layer_max/{layer_name}', max_norm, step)
        
        # 每100步打印详细信息
        if step % 100 == 0:
            print(f"Step {step} - Total: {total_norm:.4f}, LoRA: {lora_norm:.4f}, Non-LoRA: {non_lora_norm:.4f}, Max: {max_grad:.4f}")
            print(f"  LoRA count: {lora_count}, Non-LoRA count: {non_lora_count}")
            
            # 打印各组件梯度统计
            print("  Component gradients:")
            for comp_name, comp_data in component_stats.items():
                if comp_data['count'] > 0:
                    comp_norm = comp_data['norm'] ** 0.5
                    print(f"    {comp_name}: {comp_norm:.4f} ({comp_data['count']} params)")
            
            if step == 0:  # 只在第一步打印一些LoRA参数名称用于调试
                lora_names = [name for name in grad_stats['param_types'].keys() if name.startswith('lora/')][:3]
                print(f"  Sample LoRA params: {lora_names}")
                
                # 调试：检查LoRA参数的requires_grad状态和梯度值
                print("  LoRA参数调试:")
                lora_param_count = 0
                lora_grad_sum = 0.0
                lora_grad_count = 0
                for name, param in model.named_parameters():
                    if ('lora_adapter' in name or 'out_proj.A.weight' in name or 'out_proj.B.weight' in name):
                        grad_norm = param.grad.norm().item() if param.grad is not None else 0.0
                        print(f"    {name}: requires_grad={param.requires_grad}, grad={'Yes' if param.grad is not None else 'No'}, grad_norm={grad_norm:.6f}")
                        if param.grad is not None:
                            lora_grad_sum += grad_norm
                            lora_grad_count += 1
                        lora_param_count += 1
                        if lora_param_count >= 5:  # 只打印前5个
                            break
                
                # 计算LoRA梯度的实际统计
                if lora_grad_count > 0:
                    print(f"  LoRA grad stats: mean={lora_grad_sum/lora_grad_count:.6f}, sum={lora_grad_sum:.6f}, count={lora_grad_count}")
                else:
                    print(f"  没有检测到LoRA梯度!")
        
        return total_norm, grad_stats

    def _check_lora_gradients_detailed(self, model, step):
        """详细检查LoRA梯度，用于调试"""
        lora_params = []
        lora_grads = []
        lora_grad_norms = []
        
        print(f"\nStep {step} - 详细LoRA梯度检查:")
        
        for name, param in model.named_parameters():
            if ('lora_adapter' in name or 'out_proj.A.weight' in name or 'out_proj.B.weight' in name):
                lora_params.append(name)
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    lora_grads.append(param.grad)
                    lora_grad_norms.append(grad_norm)
                    print(f"  {name}: grad_norm={grad_norm:.6f}, shape={param.grad.shape}")
                else:
                    print(f"  {name}: 没有梯度!")
        
        if lora_grads:
            total_lora_grad_norm = sum(lora_grad_norms)
            avg_lora_grad_norm = total_lora_grad_norm / len(lora_grads)
            max_lora_grad_norm = max(lora_grad_norms)
            min_lora_grad_norm = min(lora_grad_norms)

            print("  LoRA grad stats:")
            print(f"    参数总数: {len(lora_params)}")
            print(f"    有梯度参数: {len(lora_grads)}")
            print(f"    总梯度范数: {total_lora_grad_norm:.6f}")
            print(f"    平均梯度范数: {avg_lora_grad_norm:.6f}")
            print(f"    最大梯度范数: {max_lora_grad_norm:.6f}")
            print(f"    最小梯度范数: {min_lora_grad_norm:.6f}")
            
            # 检查梯度是否全为0
            non_zero_grads = [norm for norm in lora_grad_norms if norm > 1e-8]
            if non_zero_grads:
                print(f"    非零梯度数量: {len(non_zero_grads)}")
            else:
                print(f"    所有LoRA梯度都接近0!")
        else:
            print(f"  没有找到任何LoRA梯度!")
        
        return len(lora_grads) > 0

    @staticmethod
    def save_result(result, result_dir, filename, remove_duplicate=""):
        import json

        result_file = os.path.join(
            result_dir, "%s_rank%d.json" % (filename, get_rank())
        )
        final_result_file = os.path.join(result_dir, "%s.json" % filename)

        json.dump(result, open(result_file, "w"))

        if is_dist_avail_and_initialized():
            dist.barrier()

        if is_main_process():
            logging.warning("rank %d starts merging results." % get_rank())
            # combine results from all processes
            result = []

            for rank in range(get_world_size()):
                result_file = os.path.join(
                    result_dir, "%s_rank%d.json" % (filename, rank)
                )
                res = json.load(open(result_file, "r"))
                result += res

            if remove_duplicate:
                result_new = []
                id_list = []
                for res in result:
                    if res[remove_duplicate] not in id_list:
                        id_list.append(res[remove_duplicate])
                        result_new.append(res)
                result = result_new

            json.dump(result, open(final_result_file, "w"))
            print("result file saved to %s" % final_result_file)

        return final_result_file