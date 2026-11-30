const BLOCK_FRAMES = 2048;
const POOL_SIZE = 8;

class MonoCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.freeBlocks = Array.from({ length: POOL_SIZE }, () => new Float32Array(BLOCK_FRAMES));
    this.block = this.freeBlocks.pop();
    this.writeAt = 0;
    this.blockStartFrame = null;
    this.droppedFrames = 0;
    this.stopped = false;
    this.port.onmessage = ({ data }) => {
      if (data?.type === 'recycle' && data.buffer instanceof ArrayBuffer
          && data.buffer.byteLength === BLOCK_FRAMES * 4 && this.freeBlocks.length < POOL_SIZE) {
        this.freeBlocks.push(new Float32Array(data.buffer));
      }
      if (data?.type === 'stop') this.stopped = true;
    };
  }

  process(inputs, outputs) {
    for (const channel of outputs[0] || []) channel.fill(0);
    if (this.stopped) return false;
    const channels = inputs[0] || [];
    if (!channels.length || !channels[0]?.length) {
      this.droppedFrames += this.writeAt + (outputs[0]?.[0]?.length || 0);
      this.writeAt = 0;
      this.blockStartFrame = null;
      return true;
    }
    const frames = channels[0].length;
    for (let frame = 0; frame < frames; frame += 1) {
      if (!this.block) this.block = this.freeBlocks.pop();
      if (!this.block) {
        this.droppedFrames += frames - frame;
        this.writeAt = 0;
        this.blockStartFrame = null;
        return true;
      }
      if (this.writeAt === 0) this.blockStartFrame = currentFrame + frame;
      let mixed = 0;
      for (const channel of channels) mixed += channel[frame] || 0;
      this.block[this.writeAt++] = mixed / channels.length;
      if (this.writeAt === BLOCK_FRAMES) {
        const samples = this.block;
        this.block = this.freeBlocks.pop();
        this.writeAt = 0;
        this.port.postMessage({
          type: 'audio-block', sourceFrame: this.blockStartFrame, samples,
          droppedFrames: this.droppedFrames,
        }, [samples.buffer]);
        this.droppedFrames = 0;
        this.blockStartFrame = null;
      }
    }
    return true;
  }
}

registerProcessor('mono-capture', MonoCaptureProcessor);
