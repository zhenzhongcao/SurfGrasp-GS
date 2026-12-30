#!/usr/bin/env python3
"""Resident Batch CUDA 3DGS Counterfactual Renderer (runs in gsicpslam env).

Renders high-fidelity close-up counterfactual views of:
  1) Candidate 6-DoF grasps (virtual Franka Panda gripper Gaussians implanted into live 3DGS scene)
  2) Candidate 6-DoF placements (target ObjectSplatState transformed to imagined tabletop pose)

Binary stdin/stdout pipe protocol (zero startup overhead across episodes):
  - b"LOAD" + uint32(len) + utf8(npz_path): load scene 3DGS (xyz, rgb, op, cov6, obj_ids) -> b"OKOK"
  - b"GRIP" + uint32(len) + utf8(npz_path): load Franka gripper local Gaussians (xyz, rgb, op, cov3) -> b"OKOK"
  - b"REND" + uint32(len) + utf8(json_req): render batch of views, saves/returns raw uint8 RGB -> b"IMGS" + uint32(nbytes) + bytes
  - b"QUIT": exit cleanly.
"""
import json
import struct
import sys
import numpy as np
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("stdin closed")
        buf.extend(chunk)
    return bytes(buf)


def _proj_matrix_t(znear: float, zfar: float, tanfovx: float, tanfovy: float, device) -> torch.Tensor:
    top = tanfovy * znear
    bottom = -top
    right = tanfovx * znear
    left = -right
    P = torch.zeros((4, 4), dtype=torch.float32, device=device)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P.transpose(0, 1).contiguous()


def _cov3_to_cov6(cov3: torch.Tensor) -> torch.Tensor:
    return torch.stack([
        cov3[:, 0, 0], cov3[:, 0, 1], cov3[:, 0, 2],
        cov3[:, 1, 1], cov3[:, 1, 2], cov3[:, 2, 2],
    ], dim=-1).contiguous()


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(-1, 3, 3)
    return R.astype(np.float32)


def main():
    dev = torch.device("cuda")
    bg = torch.tensor([0.08, 0.08, 0.09], dtype=torch.float32, device=dev)
    sin = sys.stdin.buffer
    sout = sys.stdout.buffer

    scene = None  # dict of tensors: xyz, rgb, op, cov3, cov6, obj_ids
    grip = None   # dict of tensors: xyz, rgb, op, cov3

    sout.write(b"RDY!")
    sout.flush()

    while True:
        try:
            cmd = _read_exact(sin, 4)
        except EOFError:
            break

        if cmd == b"QUIT":
            break

        elif cmd == b"LOAD":
            plen = struct.unpack("<I", _read_exact(sin, 4))[0]
            path = _read_exact(sin, plen).decode("utf-8")
            d = np.load(path)
            xyz_np = np.ascontiguousarray(d["xyz"], dtype=np.float32)
            rgb_np = np.ascontiguousarray(d["rgb"], dtype=np.float32)
            op_np = np.ascontiguousarray(d["opacities"], dtype=np.float32)
            if op_np.ndim == 1:
                op_np = op_np[:, None]
            R_np = _quat_to_rotmat(d["rot_q"])
            s2_np = np.ascontiguousarray(d["scales"], dtype=np.float32) ** 2
            cov3_np = np.einsum("nij,nj,nkj->nik", R_np, s2_np, R_np).astype(np.float32)
            oid_np = np.ascontiguousarray(d["obj_ids"], dtype=np.int32)

            xyz = torch.from_numpy(xyz_np).to(dev)
            rgb = torch.from_numpy(rgb_np).to(dev)
            op = torch.from_numpy(op_np).to(dev)
            cov3 = torch.from_numpy(cov3_np).to(dev)
            cov6 = _cov3_to_cov6(cov3)
            obj_ids = torch.from_numpy(oid_np).to(dev)
            scene = {"xyz": xyz, "rgb": rgb, "op": op, "cov3": cov3, "cov6": cov6, "obj_ids": obj_ids}
            sout.write(b"OKOK")
            sout.flush()

        elif cmd == b"GRIP":
            plen = struct.unpack("<I", _read_exact(sin, 4))[0]
            path = _read_exact(sin, plen).decode("utf-8")
            d = np.load(path)
            g_xyz = torch.from_numpy(np.ascontiguousarray(d["xyz"], dtype=np.float32)).to(dev)
            g_rgb = torch.from_numpy(np.ascontiguousarray(d["rgb"], dtype=np.float32)).to(dev)
            g_op = torch.from_numpy(np.ascontiguousarray(d["op"], dtype=np.float32)).to(dev)
            if g_op.ndim == 1:
                g_op = g_op[:, None]
            g_cov3 = torch.from_numpy(np.ascontiguousarray(d["cov3"], dtype=np.float32)).to(dev)
            grip = {"xyz": g_xyz, "rgb": g_rgb, "op": g_op, "cov3": g_cov3}
            sout.write(b"OKOK")
            sout.flush()

        elif cmd == b"REND":
            rlen = struct.unpack("<I", _read_exact(sin, 4))[0]
            req = json.loads(_read_exact(sin, rlen).decode("utf-8"))
            W = int(req["W"])
            H = int(req["H"])
            fx = float(req["fx"])
            fy = float(req["fy"])
            mode = req["mode"]  # "grasp" or "place"
            items = req["items"]  # list of {T_implant, w2c_list, move_oid?}

            tanfovx = W / (2.0 * fx)
            tanfovy = H / (2.0 * fy)
            proj_t = _proj_matrix_t(0.02, 5.0, tanfovx, tanfovy, dev)
            out_frames = []

            with torch.no_grad():
                for it in items:
                    xyz = scene["xyz"]
                    rgb = scene["rgb"]
                    op = scene["op"]
                    cov6 = scene["cov6"]

                    if mode == "grasp" and grip is not None:
                        T_g = torch.tensor(it["T_tcp"], dtype=torch.float32, device=dev)
                        R_g, t_g = T_g[:3, :3], T_g[:3, 3]
                        gx = grip["xyz"] @ R_g.T + t_g[None, :]
                        gc3 = torch.matmul(torch.matmul(R_g.unsqueeze(0), grip["cov3"]), R_g.T.unsqueeze(0))
                        gc6 = _cov3_to_cov6(gc3)
                        xyz = torch.cat([xyz, gx], dim=0)
                        rgb = torch.cat([rgb, grip["rgb"]], dim=0)
                        op = torch.cat([op, grip["op"]], dim=0)
                        cov6 = torch.cat([cov6, gc6], dim=0)
                    elif mode == "place":
                        move_oid = int(it["move_oid"])
                        T_rel = torch.tensor(it["T_rel"], dtype=torch.float32, device=dev)
                        R_r, t_r = T_rel[:3, :3], T_rel[:3, 3]
                        m_obj = scene["obj_ids"] == move_oid
                        m_bg = ~m_obj
                        ox = scene["xyz"][m_obj] @ R_r.T + t_r[None, :]
                        oc3 = torch.matmul(torch.matmul(R_r.unsqueeze(0), scene["cov3"][m_obj]), R_r.T.unsqueeze(0))
                        oc6 = _cov3_to_cov6(oc3)
                        xyz = torch.cat([scene["xyz"][m_bg], ox], dim=0)
                        rgb = torch.cat([scene["rgb"][m_bg], scene["rgb"][m_obj]], dim=0)
                        op = torch.cat([scene["op"][m_bg], scene["op"][m_obj]], dim=0)
                        cov6 = torch.cat([scene["cov6"][m_bg], oc6], dim=0)

                    m2d = torch.zeros_like(xyz)
                    for w2c_arr in it["w2c_list"]:
                        w2c = torch.tensor(w2c_arr, dtype=torch.float32, device=dev)
                        viewmat = w2c.T.contiguous()
                        full_proj = viewmat @ proj_t
                        campos = viewmat.inverse()[3, :3].contiguous()
                        settings = GaussianRasterizationSettings(
                            image_height=H, image_width=W, tanfovx=tanfovx, tanfovy=tanfovy,
                            bg=bg, scale_modifier=1.0, viewmatrix=viewmat, projmatrix=full_proj,
                            sh_degree=0, campos=campos, prefiltered=False, debug=False,
                        )
                        res = GaussianRasterizer(raster_settings=settings)(
                            means3D=xyz, means2D=m2d, shs=None, colors_precomp=rgb,
                            opacities=op, scales=None, rotations=None, cov3D_precomp=cov6,
                        )
                        ren = res[1] if (res[1].ndim == 3 and res[1].shape[0] == 3) else res[0]
                        img_u8 = np.ascontiguousarray(
                            (ren.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                        )
                        out_frames.append(img_u8)

            blob = np.stack(out_frames, axis=0).tobytes() if out_frames else b""
            sout.write(b"IMGS")
            sout.write(struct.pack("<I", len(blob)))
            sout.write(blob)
            sout.flush()


if __name__ == "__main__":
    main()
