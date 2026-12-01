// Runs each WGSL matmul kernel on n x n matrices and returns its median time and output.
// Uses GPU timestamp queries when the adapter supports them, otherwise wall-clock per dispatch.
const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

export async function runWebGPU(n, A, B, kernels, reps) {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  const hasTimestamps = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({ requiredFeatures: hasTimestamps ? ['timestamp-query'] : [] });
  const info = adapter.info ?? {};
  const adapterName = [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') || 'unknown adapter';

  const U = GPUBufferUsage;
  const bytes = n * n * 4;
  const buffer = (size, usage) => device.createBuffer({ size, usage });
  const bufA = buffer(bytes, U.STORAGE | U.COPY_DST);
  const bufB = buffer(bytes, U.STORAGE | U.COPY_DST);
  const bufC = buffer(bytes, U.STORAGE | U.COPY_SRC | U.COPY_DST);
  const readC = buffer(bytes, U.MAP_READ | U.COPY_DST);
  const dims = buffer(16, U.UNIFORM | U.COPY_DST);
  device.queue.writeBuffer(bufA, 0, A);
  device.queue.writeBuffer(bufB, 0, B);
  device.queue.writeBuffer(dims, 0, new Uint32Array([n, n, n, 0]));

  let querySet, queryResolve, queryRead;
  if (hasTimestamps) {
    querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
    queryResolve = buffer(16, U.QUERY_RESOLVE | U.COPY_SRC);
    queryRead = buffer(16, U.MAP_READ | U.COPY_DST);
  }

  const results = [];
  for (const k of kernels) {
    const module = device.createShaderModule({ code: k.code });
    const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error(`${k.name}: ${errors.map((m) => `${m.lineNum}: ${m.message}`).join('; ')}`);
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const bind = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [bufA, bufB, bufC, dims].map((b, i) => ({ binding: i, resource: { buffer: b } })),
    });
    const groups = Math.ceil(n / k.tile);

    // Returns GPU time in ms (timestamps) or wall-clock time for submit -> done.
    const dispatch = async () => {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass(
        hasTimestamps ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(groups, groups);
      pass.end();
      if (hasTimestamps) {
        enc.resolveQuerySet(querySet, 0, 2, queryResolve, 0);
        enc.copyBufferToBuffer(queryResolve, 0, queryRead, 0, 16);
      }
      const t0 = performance.now();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      const wall = performance.now() - t0;
      if (!hasTimestamps) return wall;
      await queryRead.mapAsync(GPUMapMode.READ);
      const [begin, end] = new BigUint64Array(queryRead.getMappedRange());
      queryRead.unmap();
      return Number(end - begin) / 1e6;
    };

    const clear = device.createCommandEncoder();
    clear.clearBuffer(bufC);  // a stale result from the previous kernel must not pass the check
    device.queue.submit([clear.finish()]);
    await dispatch();  // warm-up
    const times = [];
    for (let r = 0; r < reps; r++) times.push(await dispatch());

    const copy = device.createCommandEncoder();
    copy.copyBufferToBuffer(bufC, 0, readC, 0, bytes);
    device.queue.submit([copy.finish()]);
    await readC.mapAsync(GPUMapMode.READ);
    const C = new Float32Array(readC.getMappedRange().slice(0));
    readC.unmap();
    results.push({ kernel: k.name, ms: median(times), C });
  }
  device.destroy();
  return { adapter: adapterName, timer: hasTimestamps ? 'GPU timestamp queries' : 'wall-clock per dispatch', results };
}
