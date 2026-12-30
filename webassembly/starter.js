// Runs a program of the chain that is a WebAssembly module: the counterpart of starter.hex. A module has its own memory and reaches
// nothing but the operations below. See a2.f90 for its form.
//
//   run(program, read, write, error, others)   returns the status. program: bytes or a module. read() gives a byte or -1, write(byte)
//                                              and error(byte) take one
//
// others:   programs   those that a kernel starts: their operations read, write and error, key() of one that has
//                      the console besides its input, begin() before a program starts and
//                      inspect() whenever it reads or writes a file. stop(status) in one of them ends the program.
//                      layer(input, write) gives the operation ask of one that may read the console besides its input,
//                      layerMemory what it reserves
//           ask        what the Linux layer asks of a kernel, see processes.js
//           reserve    bytes of memory at the start instead of the usual ones
//           linux      a call of a program that runs under it, see thread.js. opened(memory, exports) before it runs
//
// Memory of a program: 16 MB for the stack, then the table of operations, its texts and what it asks for. A stack that grows too large
// leaves the memory at 0, and the program ends. Below 0 the addresses are the last ones of 4 GB, so 2 MB there are never given. Much of
// the memory is reserved at once: a page that nobody uses costs nothing, but some browsers copy the whole memory whenever it grows.

const page = 65536, stackEnd = 256 * page, base = stackEnd + page, operations = 7, reserve = 128 * 1048576, most = 65536 - 32;
export const table = stackEnd;
const notAllowed = 98, noSpace = 99;

class Stop { constructor(status) { this.status = status; } }

export function stop(status) { throw new Stop(status); }

export function run(code, read, write, error, others = {}) {
  const programs = others.programs ?? { read, write, error, begin() {}, inspect() {} };
  let memory, program;
  try {
    memory = new WebAssembly.Memory({ initial: (others.reserve ?? reserve) / page, maximum: most });
    let free = base;
    const more = (count) => {
      const start = free;
      free += Math.ceil(Number(count) / page) * page;
      const missing = (free - memory.buffer.byteLength) / page;
      try { if (missing > 0) memory.grow(missing); } catch { throw new Stop(noSpace); }
      return BigInt(start);
    };
    program = new WebAssembly.Instance(code instanceof WebAssembly.Module ? code : new WebAssembly.Module(code), { fortos: {
      memory, base, more,
      read: () => BigInt(read()),
      write: (byte) => write(Number(byte & 255n)),
      error: (byte) => error(Number(byte & 255n)),
      stop: (status) => { throw new Stop(Number(status & 255n)); },
      start: (place) => startProgram(memory, Number(place), programs),
      ask: (place) => { if (!others.ask) throw new Stop(notAllowed); return others.ask(memory, more, Number(place)); },
      linux: (...numbers) => { if (!others.linux) throw new Stop(notAllowed); return others.linux(...numbers); },
    } });
    more(program.exports.texts?.value ?? 0);           // modules of ffc keep their texts below the stack so far
    const view = new DataView(memory.buffer);
    for (let i = 0; i < operations; i++) view.setBigUint64(table + 8 * i, BigInt(i + 1), true);
    program.exports.t0.value = BigInt(table);
    program.exports.sp.value = BigInt(stackEnd);
    others.opened?.(memory, program.exports);
    program.exports.run();
    return 0;
  } catch (reason) {
    if (reason instanceof Stop) return reason.status;
    if (reason instanceof WebAssembly.RuntimeError || reason instanceof WebAssembly.CompileError
      || reason instanceof WebAssembly.LinkError || reason instanceof RangeError) return notAllowed;
    throw reason;
  }
}

// What start_program.a2 asks for. Input and output are the console or lie in the memory of the kernel
function startProgram(memory, place, programs) {
  let view = new DataView(memory.buffer);
  const number = (at) => Number(view.getBigInt64(at, true)), argument = (distance) => number(place + distance);     // its address
  const array = (distance) => [number(argument(distance)), number(argument(distance) + 8)];
  const [code, codeLength] = array(0x48), [text, textLength] = array(0x40), [room, roomLength] = array(0x38);
  const kernel = new Uint8Array(memory.buffer);
  let taken = 0, used = 0;
  const hasBoth = number(argument(0x28)) === 2;
  const readText = () => {                             // behind the input come the keys, if the program has the right to them
    programs.inspect();
    if (taken < textLength) return kernel[text + taken++];
    return taken++ > textLength && hasBoth ? programs.key() : -1;
  };
  const writeRoom = (byte) => { programs.inspect(); if (used === roomLength) throw new Stop(noSpace); kernel[room + used++] = byte; };
  const read = number(argument(0x28)) === 0 ? programs.read : readText, write = number(argument(0x20)) === 0 ? programs.write : writeRoom;
  programs.begin(hasBoth);
  const ask = hasBoth ? programs.layer?.(() => kernel.subarray(text, text + textLength), write) : undefined;
  const status = run(kernel.slice(code, code + codeLength), read, write, programs.error, { ask, reserve: ask && programs.layerMemory });
  view.setBigInt64(argument(0x18), BigInt(used), true);
  view.setBigInt64(argument(0x10), BigInt(status), true);
}
