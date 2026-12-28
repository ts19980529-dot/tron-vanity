# tron-vanity

TRON 靓号地址生成器，查找末尾连续 N 个字符相同的地址（2～9 连）。采用分割密钥（split-key）：算力机器只拿到公钥，拿不到完整私钥。

Split-key TRON vanity address generator. The GPU machine only ever sees a public key.

> 未经第三方安全审计。靓号只有单个私钥，没有助记词，不建议存放大额资产。正式使用前先小额转入并转出一次。

## 用法

| 步骤 | 在哪里 | 命令 |
|---|---|---|
| 1 | 密钥机器 | `tron-vanity keygen --seed seed.age` |
| 2 | 算力机器 | `tron-vanity search --public-key <公钥> --run 8` |
| 3 | 密钥机器 | `tron-vanity combine --seed seed.age --offset <偏移量> --address <地址>` |

- `keygen` 用口令加密种子私钥，只输出公钥。口令无法找回，请备份 `seed.age` 和口令。
- `search` 默认使用显卡（OpenCL），加 `--cpu` 改用 CPU。它没有任何私钥参数。每个命中都会用另一套曲线实现重新计算，不一致就报错退出。
- `combine` 会核对地址，一致才在备用屏幕上显示一次最终私钥，按回车清除。它拒绝把输出写入文件或管道。
- 种子文件是标准 [age](https://age-encryption.org) 格式，也能用 `age -d seed.age` 打开。

测速：`tron-vanity search --public-key <公钥> --run 9 --max-seconds 30`。查看 OpenCL 设备：`tron-vanity devices`。

`--cpu` 在支持 AVX-512 IFMA 的处理器上很快（2 个 2.1 GHz Xeon 核心约 25 MH/s，约为 PoCL 的 50 倍）；其他处理器使用较慢的通用版本，结果相同。默认使用全部线程，可用 `--threads` 限制。

## 编译

需要 Rust 1.89 或更高版本。

```sh
# 算力机器：需要显卡驱动和 OpenCL 加载库（Debian/Ubuntu：ocl-icd-opencl-dev）
cargo build --release --locked

# 只用 CPU 搜索：不需要 OpenCL
cargo build --release --locked --no-default-features --features cpu

# 密钥机器：不含搜索功能
cargo build --release --locked --no-default-features
```

## 原理

最终私钥 = 种子私钥 + 偏移量（模 secp256k1 的阶）。算力机器从种子公钥出发不断加基点 G，因此只知道偏移量。

地址末 n 位相同，等价于 25 字节地址数据按整数取模 `58^n` 后是 `(58^n − 1) / 57` 的倍数，不必做 Base58 编码。CPU 搜索更进一步：先只看地址哈希，判断是否存在能凑成连号的校验码，8 连时约 99.8% 的地址无需计算 SHA-256。

平均尝试次数为 `58^(n−1)`：8 连约 2.2 万亿次。

## 测试

```sh
cargo test                                                    # 需要任意 OpenCL 设备，CPU 版 PoCL 即可
pip install ecdsa pycryptodome base58
python3 tests/end_to_end.py target/release/tron-vanity 4 --cpu  # 三个命令的完整流程
```

`tests/vectors.txt` 中的密钥都是公开的测试数据，不要向对应地址转账。

## 许可

自有代码按 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 双许可，任选其一。`kernels/vendor/profanity2` 来自 [1inch/profanity2](https://github.com/1inch/profanity2)，按其 [MIT 许可](kernels/vendor/profanity2/LICENSE)使用。
