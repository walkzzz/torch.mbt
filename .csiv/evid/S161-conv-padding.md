# S161 证据：conv2d 负 padding 误诊

## 探针
```
input  = zeros([1,1,4,4])
weight = zeros([1,1,2,2])
conv2d(input, weight, None, stride=0)     -> "conv2d stride must be positive"   已有判据 ✓
conv2d(input, weight, None, padding=-3)   -> "conv2d kernel larger than padded input"
conv2d(input, weight, None, padding=-10)  -> "conv2d kernel larger than padded input"
```

## 判读
不 panic，但**诊断指错方向**：
padding=-10 → padded_h = 4 - 20 = -16 → kernel(2) > -16 → 抛「kernel larger than padded input」。
用户读到的意思是「kernel 写大了」，于是去查 kernel 那一行——那里是对的。真正的错在 padding 的符号。

同族对照：`stride <= 0` 早在参数行报 `stride must be positive`。padding 缺这一句。

## avg_pool2d 一核
- `kernel <= 0` → "avg_pool2d kernel must be positive" ✓
- `stride == 0` → 按 kernel 兜底（合法默认）✓
- `stride < 0` → "avg_pool2d stride must be positive"（用 `let s = if stride == 0 { kernel } else { stride }` 之后判 s <= 0）✓
pool 一族无漏点。

## 修复
conv.mbt 在 stride 判据后加：
```
if padding < 0 { raise @core.InvalidArgument("conv2d padding must not be negative") }
```

## 登记与回归
- docs/errors.md 新增该消息一行（锚点 `padding must not be negative` + `ops/conv.mbt`）
- ops/conv_padding_sign_sprint161_wbtest.mbt 2 条：负 padding 三种写法（-1 / -10 / 带 bias）都报同一句；
  合法路径不变（padding=0/1 正常出水、stride=0 仍报 stride、kernel 真过大仍报 kernel larger）
- 四目标 1244/1244
