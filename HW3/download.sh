#!/bin/bash

# 創建 models 資料夾
mkdir -p models

echo "正在下載 Retriever 模型..."
# 下載 retriever 模型

gdown 1SELoyDBjuNv0qBtd-_9x9IVcUoWClY3e -O models/retriever.zip
unzip -q models/retriever.zip -d models/
rm models/retriever.zip

echo "正在下載 Reranker 模型..."
# 下載 reranker 模型  

gdown 1uYLi31LXZoXT8kowXas98a-74_D7fw7R -O models/reranker.zip
unzip -q models/reranker.zip -d models/
rm models/reranker.zip

echo "模型下載完成！"

