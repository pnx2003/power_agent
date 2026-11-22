"""CPU-only Qwen3 semantic embeddings for the author's GWA implementation."""
import argparse
import asyncio
import os
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()
lock = asyncio.Lock()
model = tokenizer = None


class Request(BaseModel):
    input: str | list[str]
    model: str = 'Qwen3-Embedding-4B'


@app.get('/health')
def health():
    return dict(status='ready' if model is not None else 'loading', device='cpu')


@app.post('/v1/embeddings')
async def embeddings(request: Request):
    import torch
    values = [request.input] if isinstance(request.input, str) else request.input
    async with lock:
        def encode():
            inputs = tokenizer(values, padding=True, truncation=True, max_length=8192,
                               return_tensors='pt')
            with torch.inference_mode():
                hidden = model(**inputs).last_hidden_state
                positions = inputs['attention_mask'].sum(dim=1) - 1
                vectors = hidden[torch.arange(len(values)), positions].float()
                vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
            return vectors.tolist(), int(inputs['attention_mask'].sum())
        vectors, tokens = await asyncio.to_thread(encode)
    return dict(object='list', model=request.model,
        data=[dict(object='embedding', index=i, embedding=v) for i, v in enumerate(vectors)],
        usage=dict(prompt_tokens=tokens, total_tokens=tokens))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', default='/cpfs01/models/Qwen/Qwen3-Embedding-4B')
    parser.add_argument('--port', type=int, default=19851)
    args = parser.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    import uvicorn
    torch.set_num_threads(16)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side='right')
    model = AutoModel.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).eval()
    uvicorn.run(app, host='0.0.0.0', port=args.port, log_level='warning')
