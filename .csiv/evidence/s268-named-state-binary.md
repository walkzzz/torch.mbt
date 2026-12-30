# S268 / 0.1.423 — 参数路径名与二进制状态（G13 + G06）

## 为什么这两条一起收

缺口清单里它们是两条（G13「无 `state_dict`/`named_parameters`，落盘无名键」、G06「checkpoint 只有
JSON/字符串，无二进制张量写出」），但现实里是同一个问题的两面：训练产物要能落盘，就得**有名字**
（否则插一层就整体错位）且**是字节**（几十 MB 的模型放进 `String` 不现实）。分开做会出现「有名字但
仍然只有字符串」或「有字节但仍然按位置排」的中间态，两次都要改同一批装载代码。

## 设计决策（够推翻的版本）

### 1. 名字放进 `Module` trait，而不是写成 `nn` 里的自由函数

- **备选 A（采用）**：`fn parameter_names(Self) -> Array[String]` 进 trait，容器拼路径。
- **备选 B**：用 `Tensor::name` 当键，`named_parameters` 读 `p.name`，重名报错。
- **推翻 B 的判据**：`Sequential(Linear, ReLU, Linear)` 的两个 `weight` 都是 `"weight"`，B 会在
  最常见的一种模型结构上直接报「重名」。要么让 B 容忍重名（那 `load_state_dict` 按名找槽位就不成立），
  要么要求调用方手工给每个 tensor 起名（那是把容器知识推给用户，而 `Tensor::name` 是共享的活对象，
  同一个层在两处出现时名字会互相覆盖）。
- **代价**（已知并接受）：MoonBit trait 没有默认实现，26 个模块与 2 个测试替身都要自己写一段；
  对外部实现者是破坏性变更。写进 `docs/limits.md` 与 CHANGELOG 的「变更」。
- **试探证据**：先在临时模块里试了 trait 默认方法（`Type A does not implement trait M … method g is missing`），
  确认无默认实现，再决定「必须逐个实现」而不是「先写默认再慢慢补」。

### 2. 二进制格式用「魔数 + 版本 + 计数」，读侧逐字段判长度

- 交付物是 `Bytes` 不是文件：本仓零文件 IO（`moon.mod` 无外部依赖，`tensor.load_tensor` 收的是
  `String` 不是路径），所以「落盘」这一步明确交给调用方，`save_state` 的输出就是文件内容。
- 逐字段判长度而不是只判总长：一个截断的载荷要说出**哪个字段**不够（`… truncated before the entry payload`），
  而不是笼统的「长度不对」。
- 数据一律 8 字节 `f64`：`data` 本身是 `Array[Double]`，`dtype` 是 `cast_value` 保证的存贮宽度；
  按 `dtype` 宽写出会在 f64 → f16 上丢信息，读回来就不是同一个张量。

### 3. 装载按名找槽位，且先判后写

- 顺序无关是 G13 的全部意义（插一层不错位），所以查表按名字而不是下标。
- 缺名 / 多名 / 重名 / 形状不符四种拒绝都在写任何参数之前判完：参数是活张量，半途失败会留下
  「前两个是新的、其余是旧的」这种没人要也无法检测的状态。这条与 `load_parameters` 的既有口径一致。

## 开发期（构造期的红）

本版属「先绿后破坏」形态（纯新增），`moon check --deny-warn`（默认 + native）首次即干净，
门禁首轮 36/37（只差 `moon info + mbti drift`，因为 mbti 尚未随 feat 提交）→ feat 提交后 37/37。

开发期自然红 4 条，全是本轮自己的错：

1. `for name, tensor in entries` 在 `Array[(String, Tensor)]` 上绑的是**下标与元组**，不是解构
   （`Type Int has no method length`），改成 `entry.0` / `entry.1`。
2. `Bytes::to_unchecked_string`（`#unsafe`）对切片出来的字节直接 `unreachable`：它只是把内存当成
   String 头，只有来自字符串的 `Bytes` 才安全。改成魔数按字节 `equal_to_bytes`、名字走 `@utf8.decode`
   （后者还需要在 `nn/moon.pkg` 加 `moonlang/core/encoding/utf8`）。
3. `BytesView::clamped_view(start, end)` 是**带标签**参数，位置传参报 `requires 0 positional arguments`。
4. `assert_eq` 拿 `DType` 直接比报「没有 `Debug` 实现」，改比 `.to_str()`；`t.set_name()` 返回 `Tensor`，
   裸调用触发 `unused_value` 警告（本仓对 warning 零容忍），改 `ignore(...)`。

另外两处口径修正：`Linear::new` 的参数**默认不是 f32**（写 `1e-40` 期望下溢成 0，实际保留），
改用 `1e-46`（f32 最小次正规数以下）才是「不转 dtype 就会留下值」的判据；状态头部截断的期望值
第一版写成 12 字节（那是「版本与计数都不够」）而不是 16 字节（「有计数、没有条目」），两条消息不同。

## 定向破坏（13 处，13 杀，无等价变异）

| # | 变异 | 结果 |
|---|---|---|
| M1 | dtype 标签：`F32` 写成 `F64` 的 `1` | 杀（长度/长度断言红） |
| M2 | 整数读取只拼 3 个字节 | 杀 |
| M3 | `numel` 从 `0L` 起 | 杀（rank 0 与所有形状） |
| M4 | CUDA 序号被写成 0 | 杀（`cuda:3` 断言） |
| M5 | `requires_grad` 读反 | 杀 |
| M6 | 魔数永不比较 | 杀（坏魔数用例） |
| M7 | 尾字节容忍（`!=` 改 `<`） | 杀（多一个字节用例） |
| M8 | `prefix_names` 不加路径段 | 杀（键变 `weight`，重名） |
| M9 | 同模块重名检查关掉 | 杀（`names two parameters 'w'`） |
| M10 | 装载不转 dtype | 杀（`1e-46` 落地） |
| M11 | 装载的形状检查关掉 | 杀 |
| M12 | 状态版本检查关掉 | 杀 |
| M13 | 尾字节检查写反（`!=` 改 `>`） | 杀 |

每处都先写回原快照、`os.utime(+9s)` + `sleep(1.3)` 再跑 `moon test -p`；13 处都命中补丁（无 PATCH-MISS），
也没有出现「改了但它测不到」的等价变异。

## 门禁与发布

- `moon fmt` / `moon info` / `moon check --deny-warn`（默认 + native）/ `moon test` = 1657/1657。
- `quality_gate.ps1 -QualityOnly` **37/37** ×2（feat 后、used 行后）。
- `check_errors`：首轮报 13 条未登记（只扫已跟踪文件），补 39 行后 `messages=242`、`problems: []`。
- 边界写进 `docs/limits.md` 四条；用法新增 `docs/usage.md` §8.16；`docs/architecture.md` 增一段
  「两套落盘口径按要不要名字区分」。
- 发版：`bump 0.1.423` → used 表 137 条 → tag `v0.1.423` → `git push --atomic`。
