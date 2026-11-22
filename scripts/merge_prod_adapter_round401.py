"""Merge an actual trained ProD/SFT adapter for the existing SGLang runtime."""
import argparse
from pathlib import Path

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',required=True)
    parser.add_argument('--adapter',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    from transformers import AutoModelForImageTextToText,AutoTokenizer
    from peft import PeftModel
    model=AutoModelForImageTextToText.from_pretrained(args.base,torch_dtype='auto',device_map='cpu')
    model=PeftModel.from_pretrained(model,args.adapter).merge_and_unload()
    model.save_pretrained(args.output,safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.output)
