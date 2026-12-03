# 项目介绍

在昇腾 A5 推理服务中，多个请求可以复用相同前缀的 KV 缓存，减少重复的预填充计算。本仓的 [LMCache v0.4.5 补丁](./lmcache-v0.4.5-a5-ndr.patch) 修改 LMCache 引擎和 Mooncake Store 连接器，使本地 DDR 缓存可以与远端 NVMe over Fabrics（NoF）SSD 配合使用。

- **参数面直读。** 引擎新增 `retrieve_direct` 接口。启用 `extra_config.mooncake_ndr_read` 并配合 LMCache-Ascend 注册 vLLM 分配的 NPU HBM 页后，Mooncake 可以把 SSD 上的完整缓存块直接读入目标页。已直读的块跳过 DDR 到 HBM 的拷贝，并与本地命中的块一起计入连续命中前缀。
- **数据面中转。** 启用 `extra_config.mooncake_nof_only` 并关闭 `extra_config.mooncake_ndr_read` 后，连接器通过数据面 RDMA 将 SSD 数据读入 LMCache 已注册的 DDR 缓冲区，再由昇腾适配层回填 HBM。两种模式写入 SSD 时都以 DDR 为源。补丁校验 Mooncake 的路由和副本配置，并在原生 I/O 结束后才释放相应缓冲区。
- **查询与故障处理。** 连接器分批查询缓存键，遇到第一个未命中或查询失败的键即停止累计。远端后端的恢复探测会读回并校验测试块；ZMQ 卸载服务由处理请求的线程关闭套接字。

已有 Mooncake Store 的部署可单独使用批量前缀查询。将补丁应用到上游 LMCache `v0.4.5` 并重新安装后，该功能默认每批最多查询 256 个键，可通过 LMCache 配置中的 `extra_config.mooncake_lookup_batch_size` 调整。它无需启用 SSD 直读；旧版 Mooncake 若只提供 `is_exist`，连接器会逐键查询。
