# RDGCNN_projects
training and test,使用了modelnet40数据集进行基于随机忆阻器的分裂的动态图的卷积方法进行三维点云的分类任务，在服务器上使用4090训练，训练命令为：CUDA_VISIBLE_DEVICES=3 nohup python main_training_script.py --data_dir ./modelnet40_ply_hdf5_2048 --epochs 250 --batch_size 64 --learning_rate 0.1 --k 20 --rank 12 --dropout 0.5 --scheduler cosine --step_size 20 --gamma 0.7 > training.log 2>&amp;1 &amp;，测试集的最佳准确率大约83.64%
