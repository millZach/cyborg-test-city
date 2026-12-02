import { DataTexture, FloatType, RGBAFormat } from 'three/webgpu';
import type { DebrisObstacleBox } from '../physics/types.ts';
import type { Building } from '../world/types.ts';

type Reflector = Pick<Building, 'lo' | 'hi' | 'tone' | 'facade' | 'paneFirst' | 'paneEnd'>;

/** Two RGBA texels per box. Internal boxes enclose the as-built district. Only the leaves
 * shrink on damage. A missed box points past all its descendants for stackless GPU traversal. */
export class ReflectionBuildings {
  readonly texture: DataTexture;
  readonly paneOwners: Float32Array;
  private readonly leaves: Int32Array;
  private readonly data: Float32Array;

  constructor(buildings: readonly Reflector[], paneCapacity: number) {
    this.paneOwners = new Float32Array(paneCapacity);
    this.leaves = new Int32Array(buildings.length);
    const rows = Math.max(1, 2 * buildings.length - 1);
    this.data = new Float32Array(rows * 8);
    this.texture = new DataTexture(this.data, 2, rows, RGBAFormat, FloatType);
    this.texture.needsUpdate = true;
    let next = 0;
    const write = (indices: number[]) => {
      const row = next++;
      const offset = row * 8;
      const lo = [Infinity, Infinity, Infinity];
      const hi = [-Infinity, -Infinity, -Infinity];
      for (const index of indices) {
        const b = buildings[index];
        for (let axis = 0; axis < 3; axis++) {
          lo[axis] = Math.min(lo[axis], b.lo[axis]);
          hi[axis] = Math.max(hi[axis], b.hi[axis]);
        }
      }
      this.data.set(lo, offset);
      this.data.set(hi, offset + 4);
      if (indices.length === 1) {
        const index = indices[0];
        const building = buildings[index];
        this.leaves[index] = row;
        this.data[offset + 7] = (index + 1) * 32 + building.facade * 8 + building.tone;
        this.paneOwners.fill(index + 1, building.paneFirst, building.paneEnd);
      } else {
        const axis = hi[0] - lo[0] >= hi[1] - lo[1] ? 0 : 1;
        const center = (i: number) => buildings[i].lo[axis] + buildings[i].hi[axis];
        indices.sort((a, b) => center(a) - center(b));
        const mid = Math.floor(indices.length / 2);
        write(indices.slice(0, mid));
        write(indices.slice(mid));
      }
      this.data[offset + 3] = next;
    };
    if (buildings.length) write(buildings.map((_, i) => i));
    else this.data[3] = 1;
  }

  /** Reuse the enclosing box of surviving slabs and walls from the structural sync. */
  setBounds(index: number, box?: DebrisObstacleBox): void {
    const row = this.leaves[index] * 8;
    const data = this.data;
    if (box) {
      if (data[row] === Math.fround(box.minX) && data[row + 1] === Math.fround(box.minY) &&
          data[row + 2] === Math.fround(box.minZ) && data[row + 4] === Math.fround(box.maxX) &&
          data[row + 5] === Math.fround(box.maxY) && data[row + 6] === Math.fround(box.maxZ)) return;
      data[row] = box.minX;
      data[row + 1] = box.minY;
      data[row + 2] = box.minZ;
      data[row + 4] = box.maxX;
      data[row + 5] = box.maxY;
      data[row + 6] = box.maxZ;
    } else {
      if (data[row + 6] < data[row + 2]) return;
      data[row + 6] = data[row + 2] - 1;
    }
    this.texture.needsUpdate = true;
  }
}
