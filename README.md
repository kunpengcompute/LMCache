# LMCache v0.4.5 昇腾 A5 NDR 补丁

[lmcache-v0.4.5-a5-ndr.patch](./lmcache-v0.4.5-a5-ndr.patch) 为 LMCache v0.4.5 增加 Mooncake NDR 直读接口。在配套的昇腾 A5 推理环境中，Mooncake 通过 NVMe over Fabrics（NVMe-oF，简称 NoF）从远端 SSD 读取完整的 KV 缓存块，直接写入 vLLM 最终的分页 NPU HBM（高带宽内存），省去 SSD 读取时的 CPU 数据中转。

CPU 缓存命中仍由 CPU 回填 NPU。写入 SSD 仍经 CPU 缓冲区，远端写入使用一个 NoF 副本、零个内存副本。直读默认关闭。配套实现面向 GLM-5.2 W4A4C8 场景。

## 准备环境

只应用补丁需要 Git 和 LMCache 源码。运行直读还需要一套已部署的昇腾 A5 推理环境，以及支持 `parameter_direct` 和 NoF 的 Mooncake RDMA Store。源码基线如下：

| 组件 | 基线版本或分支 | 基线提交 |
| --- | --- | --- |
| LMCache | [v0.4.5](https://github.com/LMCache/LMCache/releases/tag/v0.4.5) | `a7934b7945f9a305a5cd1ff01e6f735a46ef5298` |
| LMCache-Ascend | `dsv4_support_045` | `39f2b040dad4b0b8a5b8e0a0f41282b3a700e43c` |
| kvcache-ops（LMCache-Ascend 子模块） | LMCache-Ascend 基线锁定版本 | `c3db0eb71c33957941a0b0cbfbc002aea5607796` |
| Mooncake | `parameter-task-new` | `af97d647a67a17586ac816804acbc9fde538f682` |
| vllm-ascend | `parameter-plane-v0.30.0rc1` | `721310800e0313058eed5d256da628141597478d` |

本仓提供 LMCache 侧补丁。部署时还需取得 LMCache-Ascend 和 kvcache-ops 的配套 NDR 改动，并准备上述 Mooncake 分支的 NoF 构建产物，以及配套版本的 vllm-ascend。

## 应用补丁

在 Bash 中，从 **本补丁仓的根目录**执行以下命令。命令会在同级目录检出一份独立的 LMCache 源码，并关闭 Git 的自动换行转换，以便补丁匹配源文件的 LF 换行。

```bash
patch_file="$PWD/lmcache-v0.4.5-a5-ndr.patch"
git clone --config core.autocrlf=false --branch v0.4.5 --single-branch \
  https://github.com/LMCache/LMCache.git ../LMCache-v0.4.5-a5-ndr &&
  cd ../LMCache-v0.4.5-a5-ndr &&
  git switch -c a5-ndr-v0.4.5
```

在同一个终端继续执行。先检查补丁，然后应用到工作区和 Git 暂存区。

```bash
git apply --check --index "$patch_file" &&
  git apply --index "$patch_file" &&
  git diff --cached --check &&
  git diff --cached --stat
```

成功时，统计应显示 **4 个文件变更，新增 265 行、删除 5 行**。`patch does not apply` 通常需要检查三项：`git rev-parse HEAD` 是否与基线提交一致，源码和补丁文件是否使用 LF 换行，以及源码工作区是否已经应用过补丁或存在本地改动。

## 启用直读

在目标 Linux 环境中，先安装配套 Mooncake 构建，并备齐昇腾环境的 Python 运行和构建依赖。激活推理服务使用的 Python 环境，在已应用补丁的 LMCache 源码根目录执行：

```bash
NO_CUDA_EXT=1 python -m pip install --no-build-isolation --no-deps .
```

`NO_CUDA_EXT=1` 跳过 CUDA 扩展构建。`--no-deps` 保留环境中已安装的配套依赖，所需依赖应提前装齐。随后按部署流程安装配套 LMCache-Ascend 和 vllm-ascend。

1. 以配套 LMCache-Ascend 源码中的 `examples/mooncake_ndr/lmcache.yaml` 为起点，将 `remote_url` 和 CPU 缓存容量改为部署环境的值。
2. 保留 `remote_serde: naive`、`extra_config.mooncake_ndr_read: true` 和 `extra_config.save_chunk_meta: false`。直读只支持完整块，`chunk_size` 须为 32 的正整数倍（单位为 token）。保留示例中关闭逐层读取、异步加载和 LMCache 内部 PD/P2P 的设置。
3. 准备包含本机设备映射和 NoF SSD 池配置的 Mooncake JSON，设置 `protocol` 为 `rdma`、`ascend_transfer.mode` 为 `parameter_direct`。在现有 vLLM 启动脚本中设置以下变量，将示例路径替换为本机真实路径：

   ```bash
   export LMCACHE_CONFIG_FILE=/path/to/lmcache.yaml
   export MOONCAKE_CONFIG_PATH=/path/to/mooncake-parameter-direct-nof.json
   ```

首次测试请使用独立的远端缓存空间，避免读取旧版元数据、序列化格式或 KV 布局生成的对象。

## 验证与回退

- **确认初始化**。启动推理后，查看各 NPU worker 是否出现 `Mooncake NDR registered … HBM regions, … groups, … bytes/chunk`。这条日志表示 HBM 缓冲区已注册。
- **确认 SSD 直读生效**。先用一条包含完整缓存块的请求写入远端 SSD 并确认写入完成，再在对应前缀未命中本地 CPU 缓存的条件下重放请求。结合 Mooncake/NoF 指标确认发生了 SSD 读取，并核对推理结果。补丁应用和回退已在源码基线上验证，端到端读写仍需在目标硬件上验证。
- **关闭直读**。将 `extra_config.mooncake_ndr_read` 设为 `false`，改用对应的常规部署配置并重启服务。若要撤销源码补丁，在用于打补丁的同一终端、LMCache 源码根目录中执行：

  ```bash
  git apply --reverse --check --index "$patch_file" &&
    git apply --reverse --index "$patch_file"
  ```

  若已经安装打补丁后的 Python 包，回退源码后还需重新安装所需版本并重启服务。接口和资源释放机制见应用补丁后新增的 `docs/design/v1/storage_backend/connector/mooncake_ndr.md`。
