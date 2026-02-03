#!/bin/bash
# 启动 vLLM OpenAI API 服务器
python -m vllm.entrypoints.openai.api_server \
  --model /root/autodl-tmp/qwen-7b-chat \
  --served-model-name qwen-7b \
  --api-key your-key-here \
  --port 8000 \
  --max-model-len 2048
