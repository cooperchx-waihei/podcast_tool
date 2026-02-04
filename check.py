import google.generativeai as genai

genai.configure(api_key="你的_GOOGLE_API_KEY")

print("正在查询可用模型...")
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)