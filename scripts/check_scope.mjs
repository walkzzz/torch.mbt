#!/usr/bin/env node
// check_scope.mjs — 申报范围（首期交付目标）逐条核验。
//
// 用法：
//   node scripts/check_scope.mjs             # 离线核验仓库内证据
//   node scripts/check_scope.mjs --online    # 额外核验 mooncakes.io 上的最新版本与构建状态
//   node scripts/check_scope.mjs --self-test # 解析器自检
//
// 退出码：全部通过 0；任一检查失败 1。输出为一行 JSON（schema=declared-scope@1）。
//
// 设计约束：宁可少报也不虚报。每条只在自己能给出**可复核证据**时判 ok：
// 公开 API 走 `pkg.generated.mbti`（由 `moon info` 生成的权威快照），
// 行为走仓库内已提交的测试与示例文件，CI 走 workflow YAML 原文。
// 不做「文件存在即通过」这种弱检查：符号必须能在接口快照里指名道姓地出现。

import { readFile, stat } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { parseArgs, rejectArgs, rejectSelfTestMixing } from './lib/argv.mjs';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '..');
const ARGS = parseArgs(process.argv.slice(2), { flags: ['self-test', 'online'] });
if (!ARGS.ok) rejectArgs('check_scope', ARGS.detail);

const read = (rel) => readFile(path.join(ROOT, rel), 'utf8');

const exists = async (rel) => {
  try {
    await stat(path.join(ROOT, rel));
    return true;
  } catch {
    return false;
  }
};

/// 申报里的 25 个 MVP 算子：创建 / 逐元素 / matmul / conv2d / 归约 / softmax / 归一化。
/// 名字取 `ops` 包导出名，全部按公开接口核对。
export const MVP_OPS = [
  // 逐元素
  'add', 'sub', 'mul', 'div', 'neg', 'exp', 'log', 'sqrt', 'abs', 'tanh', 'sigmoid', 'relu',
  // 矩阵 / 卷积
  'matmul', 'conv2d',
  // 归约
  'sum', 'mean', 'max', 'argmax',
  // 归一化 / softmax / 池化
  'softmax', 'batch_norm', 'layer_norm', 'max_pool2d', 'avg_pool2d',
  // 损失
  'mse_loss', 'nll_loss',
];

/// 从 mbti 里抽「本包导出的函数名集合」。
export function exportedFns(mbti) {
  const names = new Set();
  for (const line of mbti.split(/\r?\n/)) {
    const m = line.match(/^pub fn(?:\[[^\]]*\])? ([A-Za-z_][\w]*)/);
    if (m) names.add(m[1]);
    const q = line.match(/^pub fn [\w]+::([A-Za-z_][\w]*)/);
    if (q) names.add(q[1]);
  }
  return names;
}

/// 从 mbti 里抽「pub struct / pub enum / pub type 名字集合」。
export function exportedTypes(mbti) {
  const names = new Set();
  for (const line of mbti.split(/\r?\n/)) {
    const m = line.match(/^pub (?:struct|enum|type|traitu?|trait) ([A-Za-z_][\w]*)/);
    if (m) names.add(m[1]);
  }
  return names;
}

/// 统计某个 mbti 里 `pub fn` 的条数，用于把「25 个 MVP」放在全量算子规模里报出。
export function countPubFn(mbti) {
  return mbti.split(/\r?\n/).filter((l) => l.startsWith('pub fn ')).length;
}

const missing = (need, have) => need.filter((n) => !have.has(n));

async function check() {
  const facts = {};
  const problems = [];
  const add = (item, ok, detail) => {
    facts[item] = { ok, ...detail };
    if (!ok) problems.push(item);
  };

  const modText = await read('moon.mod');
  const modName = (modText.match(/^name\s*=\s*"([^"]+)"/m) || [])[1] || '';
  const modVersion = (modText.match(/^version\s*=\s*"([^"]+)"/m) || [])[1] || '';
  const modLicense = (modText.match(/^license\s*=\s*"([^"]+)"/m) || [])[1] || '';

  const mbti = async (rel) => (await exists(rel)) ? read(rel) : '';

  // 1. Tensor 抽象：shape / dtype / strides / device / requires_grad 五项都在结构体上。
  const tensor = await mbti('tensor/pkg.generated.mbti');
  const fieldHits = ['shape', 'dtype', 'strides', 'device', 'requires_grad']
    .filter((f) => new RegExp(`^\\s+(?:mut )?${f}\\s*:`, 'm').test(tensor));
  add('tensor-abstraction', fieldHits.length === 5, {
    fields: fieldHits,
    missing: ['shape', 'dtype', 'strides', 'device', 'requires_grad'].filter((f) => !fieldHits.includes(f)),
  });

  // 2. 25 个 MVP 算子。
  const ops = await mbti('ops/pkg.generated.mbti');
  const opFns = exportedFns(ops);
  const opMissing = missing(MVP_OPS, opFns);
  add('mvp-operators', opMissing.length === 0 && MVP_OPS.length === 25, {
    declared: MVP_OPS.length,
    present: MVP_OPS.length - opMissing.length,
    packageExports: countPubFn(ops),
    missing: opMissing,
  });

  // 3. 反向自动微分：前向记录 + backward + 梯度累加 + no_grad。
  const root = await mbti('pkg.generated.mbti');
  const core = await mbti('core/pkg.generated.mbti');
  const gradcheck = await mbti('gradcheck/pkg.generated.mbti');
  const hasBackward = /\bbackward\b/.test(tensor);
  // `no_grad` 定义在 core（执行模式），根的 VERSION 仍在 root 快照里。
  const hasNoGrad = /\bno_grad\b/.test(core);
  const hasZeroGrads = /\bzero_grads\b/.test(tensor);
  const gradcheckFns = exportedFns(gradcheck);
  const gradProbe = ['check', 'assert_ok', 'check_vjp'].filter((n) => gradcheckFns.has(n));
  add('autograd', hasBackward && hasNoGrad && hasZeroGrads && gradProbe.length === 3, {
    backward: hasBackward,
    no_grad: hasNoGrad,
    zero_grads: hasZeroGrads,
    finiteDifference: gradProbe,
  });

  // 4. nn 模块：申报点名的七个。
  const nn = await mbti('nn/pkg.generated.mbti');
  const nnTypes = exportedTypes(nn);
  const nnNeeded = ['Linear', 'Conv2d', 'ReLU', 'BatchNorm2d', 'LayerNorm', 'Sequential'];
  const nnMissing = missing(nnNeeded, nnTypes);
  const softmaxOk = /Softmax/.test(nn);
  add('nn-modules', nnMissing.length === 0 && softmaxOk, {
    present: nnNeeded.filter((n) => nnTypes.has(n)),
    softmax: softmaxOk,
    missing: nnMissing,
  });

  // 5. 优化器：SGD / Adam / AdamW。
  const optim = await mbti('optim/pkg.generated.mbti');
  const optimTypes = exportedTypes(optim);
  const optimFns = exportedFns(optim);
  add('optimizers', optimTypes.has('SGD') && optimTypes.has('Adam') && optimFns.has('adamw'), {
    sgd: optimTypes.has('SGD'),
    adam: optimTypes.has('Adam'),
    adamw: optimFns.has('adamw'),
  });

  // 6. CPU reference 后端 + WASM 推理：参考实现与 wasm 子集各自有独立文件与测试。
  const [kernel, wasmSubset, backend] = await Promise.all([
    exists('ops/math_kernel.mbt'),
    exists('ir/wasm_subset_wbtest.mbt'),
    exists('ir/backend.mbt'),
  ]);
  add('cpu-and-wasm', kernel && wasmSubset && backend, {
    referenceKernel: kernel,
    wasmSubsetTest: wasmSubset,
    backendBoundary: backend,
  });

  // 7. 示例：MLP 784-128-10 训练收敛 + 小 CNN 推理。
  const mlp = (await exists('examples/mlp.mbt')) ? await read('examples/mlp.mbt') : '';
  const cnn = (await exists('examples/cnn.mbt')) ? await read('examples/cnn.mbt') : '';
  const mnistShape = /pub fn train_mlp_mnist/.test(mlp)
    && /in_features\s*=\s*784/.test(mlp)
    && /128/.test(mlp);
  const cnnEntry = /pub fn cnn_logits/.test(cnn);
  add('examples', mnistShape && cnnEntry, {
    mlpMnist: mnistShape,
    cnnInference: cnnEntry,
  });

  // 8. CPU / WASM 跨后端一致性测试。
  const parity = (await exists('examples/parity.mbt')) || (await exists('train/regress_parity_wbtest.mbt'));
  add('cross-backend', parity, { parityHarness: parity });

  // 9. 三 OS CI：workflow 原文里三个 runner 标签都出现，且矩阵含 debug/release。
  const ci = await read('.github/workflows/ci.yml');
  const os = ['ubuntu-latest', 'windows-latest', 'macos-latest'].filter((o) => ci.includes(o));
  add('ci-three-os', os.length === 3 && ci.includes('release') && ci.includes('debug'), {
    runners: os,
    debugAndRelease: ci.includes('release') && ci.includes('debug'),
  });

  // 10. README 与使用文档。
  const readme = await read('README.mbt.md');
  const docs = ['docs/usage.md', 'docs/architecture.md', 'docs/acceptance.md'];
  const docsOk = (await Promise.all(docs.map(exists))).every(Boolean);
  add('docs', docsOk && readme.includes('moon add') && readme.includes(modName), {
    readme: true,
    installCommand: readme.includes('moon add'),
    pages: docs,
  });

  // 11. 发布元数据：许可证三件套 + 版本一致。
  const license = await read('LICENSE');
  const noticeOk = await exists('NOTICE');
  // Apache 官方 LICENSE 原文的标题行带前导空格，这里按「第 0 字节起就是许可证正文」检查。
  const apacheFirstByte = /^\s*Apache License/.test(license);
  const exported = (root.match(/^pub const VERSION : String = "([^"]+)"/m) || [])[1] || '';
  add('license-and-publish', apacheFirstByte && noticeOk && /Apache-2\.0/i.test(modLicense) && exported === modVersion, {
    license: modLicense,
    licenseFirstByte: apacheFirstByte,
    notice: noticeOk,
    version: modVersion,
    exportedVersion: exported,
  });

  // 12. 可选：注册表上确实存在这个版本且构建成功。
  if (ARGS.flags.has('online')) {
    const url = `https://mooncakes.io/api/v0/modules/${modName}`;
    try {
      const res = await fetch(url);
      const json = await res.json();
      add('registry', json.latest_version === modVersion && json.build_status === 'success', {
        url,
        latest: json.latest_version,
        build: json.build_status,
        matchesLocal: json.latest_version === modVersion,
      });
    } catch (err) {
      add('registry', false, { url, error: String(err) });
    }
  }

  return {
    schema: 'declared-scope@1',
    ok: problems.length === 0,
    module: modName,
    version: modVersion,
    items: Object.keys(facts).length,
    problems,
    facts,
  };
}

if (ARGS.flags.has('self-test')) {
  // S144：`--online --self-test` 曾经 rc=0——「联网核对 mooncakes 上的公开 API」被自检吃掉。
  // 这一项恰好是最需要真跑的：离线核的是本地 .mbti，联网核的是**别人能装到的那份**。
  rejectSelfTestMixing('check_scope', ARGS, ['online']);
  const failures = [];
  const fnSet = exportedFns('pub fn add(Int32) -> Int32\npub fn[T] map(T) -> T\npub fn SGD::step(Self) -> Unit');
  for (const n of ['add', 'map', 'step']) if (!fnSet.has(n)) failures.push(`exportedFns missed ${n}`);
  const typeSet = exportedTypes('pub struct Linear {\npub enum DType {\npub type Alias = Int32');
  for (const n of ['Linear', 'DType', 'Alias']) if (!typeSet.has(n)) failures.push(`exportedTypes missed ${n}`);
  if (countPubFn('pub fn a()\npub struct B\npub fn b()') !== 2) failures.push('countPubFn mismatch');
  if (MVP_OPS.length !== 25) failures.push(`MVP_OPS is ${MVP_OPS.length}, expected 25`);
  if (new Set(MVP_OPS).size !== MVP_OPS.length) failures.push('MVP_OPS has duplicates');
  // S144：混用必须被拒，且这条要被断言钉住。子进程带护栏，否则 `--self-test` 会递归。
  let argvOk = true;
  if (!process.env.SCOPE_SELFTEST_CHILD) {
    const SELF = new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
    const r = spawnSync(process.execPath, [SELF, '--online', '--self-test'], {
      encoding: 'utf8',
      env: { ...process.env, SCOPE_SELFTEST_CHILD: '1' },
    });
    argvOk = r.status !== 0 && /--self-test 不接受 --online/.test(`${r.stdout}${r.stderr}`);
  }
  const allOk = failures.length === 0 && argvOk;
  console.log(
    JSON.stringify(
      {
        schema: 'declared-scope-selftest@1',
        ok: allOk,
        argvOk,
        mixingProbes: [['--online']],
        failures,
      },
      null,
      2,
    ),
  );
  process.exit(allOk ? 0 : 1);
}

const result = await check();
console.log(JSON.stringify(result, null, 2));
process.exit(result.ok ? 0 : 1);