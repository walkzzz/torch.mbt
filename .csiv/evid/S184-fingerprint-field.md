# S184 证据 — 重排检测有一个「一句话关掉」的分支

日期 2026-12-26。基线 0.1.339（1312/1312），本轮 0.1.340（1314/1314）。

## 起点：S183 留的那句判据，先验了自己

S183 复盘写的判据是「不可达的 `raise` 是线索，不是结论」。这一轮不是从不可达分支出发，
而是从 `tensor/format.mbt` 里一条**可达但从未被走到**的 `None => ()` 出发——它同样零覆盖，
但它不是不可达，它是**写宽了**。

## 实测：一行字符串关掉 0.1.336 的检测

0.1.336 加 `fingerprint` 是为了堵 `checksum` 看不见的重排。`format.mbt` 的读法原本是：

```
match obj.get("fingerprint") {
  Some(stored) => match json_double(stored) {
    Some(f) => 比对（不符则拒）
    None => ()          // ← 字段在，值不是数字：当没有
  }
  None => ()            // ← 字段缺失：旧文档，放行
}
```

两个 `None` 分支在语义上被写成了一样的。实测（临时探针，实测后删除）：

```
keep fp        -> IoError: fingerprint mismatch on load: data is reordered or corrupted
fp text        -> no error
fp null        -> no error
fp gone        -> no error
csum text      -> IoError: fingerprint mismatch on load: data is reordered or corrupted
```

即：重排 `data` 之后，把 `"fingerprint":5` 改成 `"fingerprint":"x"`（或 `null`）→ 装载成功，
无任何提示。`csum text` 那一行说明重排本身仍被指纹拦得住——只要指纹字段是数字。

## 为什么 `checksum` 的同类宽松不动，`fingerprint` 的要收回

| 字段 | 同类分支 | 历史 | 处置 |
|---|---|---|---|
| `checksum` | 非数字 → 退化为重算（`None => computed`） | v0.1.32 之前的兼容窗口，`format_wbtest.mbt:72` 钉住 | 不动 |
| `fingerprint` | 非数字 → 当没有 | 0.1.336 新增，**没有旧文档**需要兼容 | 改严 |

有兼容包袱才允许宽松。`fingerprint` 从诞生起每份文档都带数字，没有一份旧文档需要「非数字
也放行」这条宽松，所以它只可能是漏洞而不是兼容。

修法一行：`None => raise @core.IoError("fingerprint is present but not a number: a document
that carries one must state it numerically")`。

## 剩下的那条边界：写进文档，不假装没有

把字段**整个删掉**同样能绕过（`fp gone -> no error`）——「字段缺失」无法区分「0.1.335 的
旧文档」与「被剥掉字段的新文档」。堵它需要文档级版本号（`mtorch-tensor/N` 之类），本版没做。

这条已写进 `docs/errors.md` 新行的「已知边界」。写进去而不是留在脑子里，是因为下一次有人
审「指纹足够吗」时，答案必须包含「不够，删字段就绕过去了」，而不是「加了指纹所以够了」。

## 回归

`tensor/fingerprint_field_sprint184_wbtest.mbt` 两条 / 四断言：

1. `"fingerprint":"x"` + 重排 → `fingerprint is present but not a number: …`
2. `"fingerprint":null` + 重排 → 同上
3. 字段缺失 + 重排 → 仍放行（旧文档必须能读）
4. 原样文档 → 放行（证明拒绝的是字段值，不是读不进去）

## 覆盖率

`tensor/format.mbt` 的 `None => ()`（285 行）从清单上消失——不是补了测试，是那个分支变成了
`raise`，由第 1、2 条断言钉住。

## 方法论语料

0.1.336 是 S180，当时我在证据文件里写了「位置加权和不是碰撞免疫的」——那是**数学上**的边界。
这一轮暴露的是**实现上**的边界：判据本身正确，但进入判据的通道可以被改窄到一个非数字就
不进入。

区分这两类边界：

- **数学边界**：判据的量程有限（等和等权替换可以构造）→ 写在证据里，是取舍
- **实现边界**：判据根本没被调用（字段被写成非数字、被删掉）→ 应尽量堵；堵不了的要写进
  用户文档，因为它决定了判据在真实攻击面下的有效范围

S180 只写了前者，把后者当成「字段可选」的细节带过去了。
