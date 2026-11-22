"""CPU import/config/API readiness only. No weights, CUDA, network or scoring calls."""
import argparse,importlib.metadata,inspect,json,os,pathlib,sys

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,required=True);args=ap.parse_args()
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(k,None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if sys.prefix==sys.base_prefix:raise RuntimeError('Run only dedicatedvenv; preserve systempackages')
    from transformers import AutoConfig,Qwen3_5ForConditionalGeneration,Qwen3_5ForCausalLM
    import transformers,torch,huggingface_hub
    config=AutoConfig.from_pretrained('/cpfs01/models/Qwen/Qwen3.5-9B',local_files_only=True)
    result={'python':sys.executable,'venv_prefix':sys.prefix,'base_prefix':sys.base_prefix,'transformers_version':transformers.__version__,'transformers_module':transformers.__file__,'torch_version':torch.__version__,'torch_module':torch.__file__,'hub_version':huggingface_hub.__version__,'hub_module':huggingface_hub.__file__,'config_class':type(config).__name__,'model_type':config.model_type,'text_model_type':config.text_config.model_type,'architecture':config.architectures,'conditional_forward_signature':str(inspect.signature(Qwen3_5ForConditionalGeneration.forward)),'causal_forward_signature':str(inspect.signature(Qwen3_5ForCausalLM.forward)),'logits_to_keep_present':all('logits_to_keep'in inspect.signature(c.forward).parameters for c in [Qwen3_5ForConditionalGeneration,Qwen3_5ForCausalLM]),'weights_cuda_model_API_VM_network_calls':0,'system_packages_mutated':False}
    assert transformers.__version__=='5.2.0'and huggingface_hub.__version__=='1.3.0'and torch.__version__=='2.9.1+cu129'
    assert config.model_type=='qwen3_5'and config.text_config.model_type=='qwen3_5_text'and result['logits_to_keep_present']
    args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
