// One ray into the standing district. Returns the reflected face's horizontal and vertical
// coordinates in metres, its facade style and its direct sun exposure. A negative style means sky.
fn reflectedFacade(boxes: texture_2d<f32>, origin: vec3f, ray: vec3f, owner: f32, sun: vec3f) -> vec4f {
  let inv = select(vec3f(-1.0), vec3f(1.0), ray >= vec3f(0.0)) / max(abs(ray), vec3f(0.00001));
  var nearest = 10000.0;
  var hit = vec4f(0.0, 0.0, -1.0, 0.0);
  var row = 0;
  let end = i32(textureDimensions(boxes, 0).y);
  while (row < end) {
    let lo = textureLoad(boxes, vec2i(0, row), 0);
    let hi = textureLoad(boxes, vec2i(1, row), 0);
    let a = (lo.xyz - origin) * inv;
    let b = (hi.xyz - origin) * inv;
    let front = min(a, b);
    let back = max(a, b);
    let enter = max(max(front.x, front.y), front.z);
    let leave = min(min(back.x, back.y), back.z);
    if (hi.z < lo.z || leave < max(enter, 0.015) || enter >= nearest) {
      row = i32(lo.w);
      continue;
    }
    row++;
    if (hi.w < 1.0 || floor(hi.w / 32.0) == owner || enter < 0.015) { continue; }
    nearest = enter;
    let point = origin + ray * enter;
    let xFace = front.x >= front.y;
    let roof = front.z >= max(front.x, front.y);
    let along = select(point.x - lo.x, point.y - lo.y, xFace);
    let light = select(-sign(ray.y) * sun.y, -sign(ray.x) * sun.x, xFace);
    hit = vec4f(along, select(point.z, -1.0, roof), hi.w % 32.0, max(light, 0.0));
  }
  return hit;
}
