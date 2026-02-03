from vllm import LLM, SamplingParams
import time

# 1. 定义模型和参数（使用你的模型路径）
model_path = "/root/autodl-tmp/qwen-7b-chat"
sampling_params = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=256)
prompts = [
    "请用中文介绍一下人工智能的发展历史。",
    "Write a Python function to calculate the Fibonacci sequence.",
    "法国的首都是哪里？这座城市有哪些著名的地标？",
]

print("="*60)
print("🚀 vLLM 性能对比测试：冷启动 vs 热启动")
print("="*60)

# ========== 2. 冷启动测试 ==========
print("\n❄️  阶段一：冷启动测试（包含所有初始化）")
print("   这模拟了服务首次启动，耗时最长。")

cold_start_begin = time.perf_counter()
# 这行会触发：加载模型、编译内核、捕获CUDA图等所有一次性工作
llm = LLM(model=model_path, max_model_len=2048)
cold_init_done = time.perf_counter()

# 第一次生成请求
outputs_1 = llm.generate(prompts, sampling_params)
cold_inference_done = time.perf_counter()

cold_init_time = cold_init_done - cold_start_begin
cold_infer_time = cold_inference_done - cold_init_done
cold_total_time = cold_inference_done - cold_start_begin

print(f"   ✅ 引擎初始化耗时: {cold_init_time:.2f} 秒")
print(f"   ✅ 第一次推理耗时: {cold_infer_time:.2f} 秒")
print(f"   🔵 冷启动总耗时: {cold_total_time:.2f} 秒")

# ========== 3. 热启动测试 ==========
print("\n🔥 阶段二：热启动测试（复用引擎）")
print("   模拟服务已就绪后处理请求，代表真实性能。")

# 关键：直接复用上面已初始化的 `llm` 对象，没有重新创建
hot_start = time.perf_counter()
outputs_2 = llm.generate(prompts, sampling_params)
hot_done = time.perf_counter()

# 计算热启动性能
total_tokens = sum(len(output.outputs[0].token_ids) for output in outputs_2)
hot_duration = hot_done - hot_start
throughput = total_tokens / hot_duration

print(f"   ✅ 热启动推理耗时: {hot_duration:.2f} 秒")
print(f"   🚀 估算吞吐量: {throughput:.2f} tokens/秒")
print(f"   📊 总生成token数: {total_tokens}")

# ========== 4. 多次热请求，查看稳定延迟 ==========
print("\n📊 阶段三：连续热请求测试（稳定状态）")
test_prompts = [prompts[0]] * 3  # 用第一个提示重复3次
durations = []

for i, prompt in enumerate(test_prompts):
    start = time.perf_counter()
    _ = llm.generate([prompt], sampling_params)
    dur = time.perf_counter() - start
    durations.append(dur)
    print(f"   热请求 {i+1} 延迟: {dur:.3f} 秒")

avg_latency = sum(durations) / len(durations)
print(f"\n📈 平均请求延迟: {avg_latency:.3f} 秒")

print("\n" + "="*60)
print("🎯 核心结论 (用于你的学习和简历):")
print(f"   1. 冷启动初始化成本: {cold_init_time:.1f} 秒 (一次性，无需优化)")
print(f"   2. vLLM 热启动吞吐量: {throughput:.1f} tokens/秒 (关键性能指标)")
print(f"   3. vLLM 平均单请求延迟: {avg_latency:.3f} 秒")
print("")
print("💡 下一步: 用相同的prompts和参数测试原生Transformers库，")
print("     对比两者的吞吐量和延迟，计算提升百分比。")
print("="*60)

# 可选：打印一个生成结果作为内容正确性验证
print("\n🔍 内容验证（最后一次生成的首条结果）:")
print(f"提示: {prompts[0][:30]}...")
print(f"生成: {outputs_2[0].outputs[0].text[:80]}...")
