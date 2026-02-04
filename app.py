import os
# 尝试从环境变量读取，如果没有则留空
dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY", "你的备用KEY")
import time
import requests
import re
from flask import Flask, render_template, request, jsonify
from bs4 import BeautifulSoup
from http import HTTPStatus
import dashscope

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

# ================= 配置区域 =================
dashscope.api_key = "sk-5e9bdbf42b0349bca541c8237d9ffa1f"
# ===========================================

def get_xiaoyuzhou_audio_url(page_url):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://www.xiaoyuzhoufm.com/"
    }
    try:
        response = requests.get(page_url, headers=headers, timeout=10)
        response.raise_for_status()
        response.encoding = response.apparent_encoding
        soup = BeautifulSoup(response.text, 'html.parser')
        meta_audio = soup.find("meta", property="og:audio")
        if meta_audio and meta_audio.get("content"):
            url = meta_audio["content"]
            return url.split("?")[0] if "?" in url else url, None
        match = re.search(r'https://[^\s"\'<>]+?\.(m4a|mp3|wav)', response.text)
        if match: return match.group(0), None
        return None, "未能解析音频"
    except Exception as e:
        return None, str(e)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/transcribe', methods=['POST'])
def transcribe():
    try:
        data = request.json
        url, error = get_xiaoyuzhou_audio_url(data.get('url'))
        if error: return jsonify({"error": error}), 400
        
        # 开启角色分离功能 (diarization_enabled)
        task_response = dashscope.audio.asr.Transcription.async_call(
            model='paraformer-v1',
            file_urls=[url],
            language_hints=['zh', 'en'],
            diarization_enabled=True  # 开启发言人识别
        )
        if task_response.status_code == HTTPStatus.OK:
            return jsonify({"task_id": task_response.output.task_id})
        return jsonify({"error": task_response.message}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/get_result/<task_id>', methods=['GET'])
def get_result(task_id):
    try:
        status_response = dashscope.audio.asr.Transcription.fetch(task=task_id)
        if status_response.status_code != HTTPStatus.OK:
            return jsonify({"status": "FAILED"})

        task_status = status_response.output['task_status']
        if task_status == 'SUCCEEDED':
            results = status_response.output.get('results', [])
            if not results: return jsonify({"status": "SUCCESS", "text": "无结果"})
            
            # 获取下载链接
            json_url = results[0].get('transcription_url') or results[0].get('sentences')
            if isinstance(json_url, str) and json_url.startswith('http'):
                detail = requests.get(json_url).json()
                sentences = detail.get('transcripts', [{}])[0].get('sentences', [])
            else:
                sentences = results[0].get('sentences', [])

            # 格式化输出：带上发言人标签
            formatted_text = ""
            last_speaker = None
            for s in sentences:
                speaker = s.get('speaker_id', '未知发言人')
                # 如果换了发言人，就换行并打印标签
                if speaker != last_speaker:
                    formatted_text += f"\n\n[发言人 {speaker}]:\n"
                    last_speaker = speaker
                formatted_text += s['text']
            
            return jsonify({"status": "SUCCESS", "text": formatted_text.strip()})
            
        return jsonify({"status": task_status if task_status in ['RUNNING', 'PENDING'] else 'FAILED'})
    except Exception as e:
        return jsonify({"status": "FAILED", "error": str(e)})

if __name__ == '__main__':

    app.run(debug=True, port=5000)
