from importlib.metadata import version
import warnings
import transformers
import transformers.models.mistral.modeling_mistral
import transformers.models.llama.modeling_llama

from reskv_snapkv.monkeypatch.reskv_mistral_hijack import (
    reskv_mistral_flash_attn2_forward,
    reskv_MistralModel_forward,
    prepare_inputs_for_generation_mistral as reskv_prepare_inputs_for_generation_mistral
)

from reskv_snapkv.monkeypatch.reskv_llama_hijack import (
    reskv_llama_flash_attn2_forward,
    reskv_LlamaModel_forward,
    prepare_inputs_for_generation_llama as reskv_prepare_inputs_for_generation_llama
)


def check_version():

    try:
        transformers_version = version("transformers")
    except Exception as e:
        print(f"Transformers not installed: {e}")
        return
    
    version_list = ['4.37', '4.38', '4.39', '4.40', '4.41', '4.42', '4.43', '4.44', '4.45']
    warning_flag = True
    for x in version_list:
        if x in transformers_version:
            warning_flag = False
            break
    
    if warning_flag:
        warnings.warn(
            f"Transformers version {transformers_version} might not be compatible with ResKV. "
            f"ResKV is tested with Transformers version {version_list}."
        )


def replace_mistral_reskv():

    check_version()
    
    transformers.models.mistral.modeling_mistral.MistralForCausalLM.prepare_inputs_for_generation = (
        reskv_prepare_inputs_for_generation_mistral
    )
    
    transformers.models.mistral.modeling_mistral.MistralFlashAttention2.forward = (
        reskv_mistral_flash_attn2_forward
    )
    
    transformers.models.mistral.modeling_mistral.MistralModel.forward = (
        reskv_MistralModel_forward
    )
    


def replace_llama_reskv():

    check_version()
    
    transformers.models.llama.modeling_llama.LlamaForCausalLM.prepare_inputs_for_generation = (
        reskv_prepare_inputs_for_generation_llama
    )
    
    transformers.models.llama.modeling_llama.LlamaFlashAttention2.forward = (
        reskv_llama_flash_attn2_forward
    )
    
    transformers.models.llama.modeling_llama.LlamaModel.forward = (
        reskv_LlamaModel_forward
    )
    