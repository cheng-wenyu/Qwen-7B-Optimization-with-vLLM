from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import time

# 1. 使用相同的模型路径和生成参数
model_path = "/root/autodl-tmp/qwen-7b-chat"
prompts = [
    "请用中文介绍一下人工智能的发展历史。",
    "Write a Python function to calculate the Fibonacci sequence.",
    "法国的首都是哪里？这座城市有哪些著名的地标？",
]
max_tokens = 256
temperature = 0.7
top_p = 0.95

print("="*60)
print("🤖 Transformers 原生性能基准测试")
print("="*60)

# 2. 加载模型和分词器（这是Transformers的标准流程）
print("加载模型...")
load_start = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
).eval()
load_time = time.perf_counter() - load_start
print(f"模型加载耗时: {load_time:.2f} 秒")

# 3. 为每个提示进行生成并计时（模拟顺序请求，无批处理优化）
total_tokens = 0
total_time = 0
results = []

for i, prompt in enumerate(prompts):
    print(f"\n处理提示 {i+1}/{len(prompts)}...")
    
    # 编码输入
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs.input_ids.shape[1]
    
    # 生成
    start_time = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p
        )
    end_time = time.perf_counter()
    
    # 解码并计算
    generation = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    tokens_generated = outputs[0].shape[0] - input_length
    
    req_time = end_time - start_time
    total_time += req_time
    total_tokens += tokens_generated
    results.append((prompt[:30], generation[:50], tokens_generated, req_time))
    
    print(f"  生成tokens: {tokens_generated}, 耗时: {req_time:.2f} 秒, 速度: {tokens_generated/req_time:.1f} toks/s")

# 4. 计算结果
throughput = total_tokens / total_time
avg_latency = total_time / len(prompts)

print("\n" + "="*60)
print("📊 Transformers 基准测试报告")
print("="*60)
print(f"总处理提示数: {len(prompts)}")
print(f"总生成token数: {total_tokens}")
print(f"总耗时: {total_time:.2f} 秒")
print(f"➡️  估算吞吐量: {throughput:.2f} tokens/秒")
print(f"➡️  平均单请求延迟: {avg_latency:.2f} 秒")
print("\n💡 将此数据与vLLM的热启动数据对比：")
print("   - vLLM 吞吐量: 148.1 tokens/秒")
print("   - vLLM 平均延迟: 1.195 秒")
print("="*60)
