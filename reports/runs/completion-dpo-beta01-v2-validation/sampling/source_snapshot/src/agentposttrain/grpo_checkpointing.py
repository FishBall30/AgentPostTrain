"""Narrow local TRL 0.24 Qwen2/PEFT GC restoration, without site-package edits."""
import importlib.metadata
import torch
from peft import PeftModel
from trl import GRPOTrainer


class NonReentrantGRPOTrainer(GRPOTrainer):
    """Restore actual non-reentrant checkpoint functions after each generation.

    TRL 0.24's unwrap context restores GC with default kwargs. This override
    restores False before old-policy logps/rewards/training forwards. Configured
    BF16 autocast is explicit on generation and log-prob forwards because BF16
    base matrix storage coexists with FP32 norms. Sampling settings, reward and
    loss formulas are unchanged; different precision paths need not yield
    identical generated tokens. Frozen library source is never modified.
    """
    def __init__(self,*args,**kwargs):
        model=kwargs.get('model');config=kwargs.get('args')
        if (args or importlib.metadata.version('trl')!='0.24.0'
                or not isinstance(model,PeftModel) or model.config.model_type!='qwen2'
                or config is None or config.use_vllm or not config.gradient_checkpointing
                or config.gradient_checkpointing_kwargs!={'use_reentrant':False}
                or config.disable_dropout is not True or model.config.use_cache is not False):
            raise ValueError('verified Qwen2 PEFT local-generation nonreentrant/dropout-disabled training contract required')
        self.checkpoint_restorations=[]
        self.gradient_forward_checks=[]
        self.generation_autocast_records=[]
        super().__init__(**kwargs)
        if self.accelerator.num_processes!=1:
            raise ValueError('this GC restoration is verified for one process only')
        self._restore_nonreentrant('after_constructor')

    def _restore_nonreentrant(self,stage):
        raw=self.accelerator.unwrap_model(self.model)
        embedding=raw.get_input_embeddings()
        hooks_before=len(embedding._forward_hooks)
        # Do not enable_input_require_grads here: repeated registration leaks
        # forward hooks. The producer/TRL construction enabled it already.
        raw.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        modes={name:getattr(module._gradient_checkpointing_func,'keywords',{}).get('use_reentrant')
               for name,module in raw.named_modules() if hasattr(module,'_gradient_checkpointing_func')}
        hooks_after=len(embedding._forward_hooks)
        if not modes or any(value is not False for value in modes.values()):
            raise ValueError('actual checkpoint implementation did not retain non-reentrant mode')
        if hooks_before!=hooks_after or hooks_after<1:
            raise ValueError('input-gradient hook missing or grew during GC restoration')
        if any(module.p!=0 for module in raw.modules() if isinstance(module,torch.nn.Dropout)):
            raise ValueError('sampling/training dropout policy differs')
        self.checkpoint_restorations.append({'stage':stage,'global_step':self.state.global_step,
            'actual_use_reentrant':False,'checkpoint_modules':len(modes),
            'input_embedding_hooks_before':hooks_before,'input_embedding_hooks_after':hooks_after})

    def _generate_single_turn(self,*args,**kwargs):
        try:
            device_type=self.accelerator.device.type
            with torch.autocast(device_type,dtype=torch.bfloat16,enabled=bool(self.args.bf16)):
                self.generation_autocast_records.append({'global_step':self.state.global_step,
                    'device_type':device_type,'configured_bf16':bool(self.args.bf16),
                    'actual_autocast_enabled':torch.is_autocast_enabled(device_type),
                    'autocast_dtype':str(torch.get_autocast_dtype(device_type))})
                return super()._generate_single_turn(*args,**kwargs)
        finally:
            # Python preserves any original generation exception as context if
            # restoration itself fails; no retry or masked generation success.
            self._restore_nonreentrant('after_generation')

    def _get_per_token_logps_and_entropies(self,model,*args,**kwargs):
        raw=self.accelerator.unwrap_model(model)
        modes=[getattr(module._gradient_checkpointing_func,'keywords',{}).get('use_reentrant')
               for module in raw.modules() if hasattr(module,'_gradient_checkpointing_func')]
        if not modes or any(mode is not False for mode in modes):
            raise ValueError('actual log-prob forward lost non-reentrant mode')
        with torch.autocast(self.accelerator.device.type,dtype=torch.bfloat16,enabled=bool(self.args.bf16)):
            self.gradient_forward_checks.append({'global_step':self.state.global_step,
                'grad_enabled':torch.is_grad_enabled(),'actual_use_reentrant':False,'checkpoint_modules':len(modes),
                'actual_autocast_enabled':torch.is_autocast_enabled(self.accelerator.device.type),
                'autocast_dtype':str(torch.get_autocast_dtype(self.accelerator.device.type))})
            return super()._get_per_token_logps_and_entropies(model,*args,**kwargs)
