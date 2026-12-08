FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# 构建时跑一遍测试，测试不过镜像就构建失败
RUN python -m pytest -q
ENTRYPOINT ["python", "-m", "kb_agent.cli"]
CMD ["chat", "carol"]
