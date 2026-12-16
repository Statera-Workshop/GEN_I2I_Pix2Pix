"""i2i.py - image-to-image translation, KITTI-STEP semantic map -> camera image (96 x 320), first-pass check (S).

    python p1/i2i.py --model pix2pix      # pix2pix | cyclegan      (needs data/kstep.npz from segrt.py --prep)
  pix2pix   Isola et al. 2017: U-Net generator + 70x70-style PatchGAN, L1 (lambda 100) + adversarial, paired
  cyclegan  Zhu et al. 2017: two ResNet generators (6 blocks), two PatchGANs, LSGAN + cycle (lambda 10), unpaired
            (maps and images drawn independently)
Metric: L1 to the real val image (0-1 RGB); chance = L1 of the mean training image. Pass: the reconstruction
loss decreased (pix2pix L1 term / CycleGAN cycle term) and val L1 < chance.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, Run, device, loss_decreased, save_grid, seed_all  # noqa: E402

NC = 20                                                   # 19 classes + void


def onehot(y):
    y = y.clone()
    y[y >= 19] = 19
    return F.one_hot(y, NC).permute(0, 3, 1, 2).float()


class UNet(nn.Module):
    def __init__(self, cin, cout, f=64):
        super().__init__()
        d = lambda i, o, bn=True: nn.Sequential(nn.Conv2d(i, o, 4, 2, 1, bias=False),
                                                *( [nn.BatchNorm2d(o)] if bn else []), nn.LeakyReLU(0.2, True))
        u = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.d1, self.d2, self.d3, self.d4 = d(cin, f, False), d(f, 2 * f), d(2 * f, 4 * f), d(4 * f, 8 * f)
        self.u1, self.u2, self.u3 = u(8 * f, 4 * f), u(8 * f, 2 * f), u(4 * f, f)
        self.out = nn.Sequential(nn.ConvTranspose2d(2 * f, cout, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        a = self.d1(x)
        b = self.d2(a)
        c = self.d3(b)
        e = self.d4(c)
        y = self.u1(e)
        y = self.u2(torch.cat([y, c], 1))
        y = self.u3(torch.cat([y, b], 1))
        return self.out(torch.cat([y, a], 1))


class ResGen(nn.Module):
    def __init__(self, cin, cout, f=48, blocks=6):
        super().__init__()
        rb = lambda: nn.Sequential(nn.Conv2d(4 * f, 4 * f, 3, 1, 1), nn.InstanceNorm2d(4 * f), nn.ReLU(True),
                                   nn.Conv2d(4 * f, 4 * f, 3, 1, 1), nn.InstanceNorm2d(4 * f))
        self.inp = nn.Sequential(nn.Conv2d(cin, f, 7, 1, 3), nn.InstanceNorm2d(f), nn.ReLU(True),
                                 nn.Conv2d(f, 2 * f, 3, 2, 1), nn.InstanceNorm2d(2 * f), nn.ReLU(True),
                                 nn.Conv2d(2 * f, 4 * f, 3, 2, 1), nn.InstanceNorm2d(4 * f), nn.ReLU(True))
        self.res = nn.ModuleList([rb() for _ in range(blocks)])
        self.out = nn.Sequential(nn.ConvTranspose2d(4 * f, 2 * f, 4, 2, 1), nn.InstanceNorm2d(2 * f), nn.ReLU(True),
                                 nn.ConvTranspose2d(2 * f, f, 4, 2, 1), nn.InstanceNorm2d(f), nn.ReLU(True),
                                 nn.Conv2d(f, cout, 7, 1, 3))

    def forward(self, x):
        h = self.inp(x)
        for r in self.res:
            h = h + r(h)
        return self.out(h)


def patchgan(cin, f=64):
    return nn.Sequential(nn.Conv2d(cin, f, 4, 2, 1), nn.LeakyReLU(0.2, True),
                         nn.Conv2d(f, 2 * f, 4, 2, 1), nn.BatchNorm2d(2 * f), nn.LeakyReLU(0.2, True),
                         nn.Conv2d(2 * f, 4 * f, 4, 1, 1), nn.BatchNorm2d(4 * f), nn.LeakyReLU(0.2, True),
                         nn.Conv2d(4 * f, 1, 4, 1, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["pix2pix", "cyclegan"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-min", type=float, default=100)
    a = ap.parse_args()
    seed_all()
    dev = device()
    z = np.load(DATA / "kstep.npz")
    img = lambda k: torch.from_numpy(z[k]).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
    xtr, xte = img("x_train"), img("x_val")
    ytr, yte = torch.from_numpy(z["y_train"]).long().to(dev), torch.from_numpy(z["y_val"]).long().to(dev)
    run = Run(f"i2i_{a.model}", "GEN", "S-train", a.max_min)
    if a.model == "pix2pix":
        G, D = UNet(NC, 3).to(dev), patchgan(NC + 3).to(dev)
        og = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
        od = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
        for step in range(1, a.steps + 1):
            j = torch.randint(0, len(xtr), (a.bs,), device=dev)
            s, x = onehot(ytr[j]), xtr[j]
            fake = G(s)
            pr, pf = D(torch.cat([s, x], 1)), D(torch.cat([s, fake.detach()], 1))
            ld = 0.5 * (F.binary_cross_entropy_with_logits(pr, torch.ones_like(pr)) +
                        F.binary_cross_entropy_with_logits(pf, torch.zeros_like(pf)))
            od.zero_grad()
            ld.backward()
            od.step()
            pg = D(torch.cat([s, fake], 1))
            l1 = F.l1_loss(fake, x)
            lg = F.binary_cross_entropy_with_logits(pg, torch.ones_like(pg)) + 100 * l1
            og.zero_grad()
            lg.backward()
            og.step()
            if step % 25 == 0:
                run.log(step, loss=l1.item(), loss_g=lg.item(), loss_d=ld.item())
            if run.out_of_time():
                break
        gen = G
    else:
        G, Fb = ResGen(NC, 3).to(dev), ResGen(3, NC).to(dev)              # map->image, image->map (logits)
        Dx, Dy = patchgan(3).to(dev), patchgan(NC).to(dev)
        og = torch.optim.Adam(list(G.parameters()) + list(Fb.parameters()), 2e-4, betas=(0.5, 0.999))
        od = torch.optim.Adam(list(Dx.parameters()) + list(Dy.parameters()), 2e-4, betas=(0.5, 0.999))
        mse = nn.MSELoss()
        for step in range(1, a.steps + 1):
            s = onehot(ytr[torch.randint(0, len(xtr), (a.bs,), device=dev)])
            x = xtr[torch.randint(0, len(xtr), (a.bs,), device=dev)]           # unpaired
            fx = torch.tanh(G(s))
            fs = torch.softmax(Fb(x), 1)
            cyc = F.l1_loss(torch.tanh(G(fs)), x) + F.l1_loss(torch.softmax(Fb(fx), 1), s)
            px, ps = Dx(fx), Dy(fs)
            lg = mse(px, torch.ones_like(px)) + mse(ps, torch.ones_like(ps)) + 10 * cyc
            og.zero_grad()
            lg.backward()
            og.step()
            qx, qxf = Dx(x), Dx(fx.detach())
            qs, qsf = Dy(s), Dy(fs.detach())
            ld = 0.5 * (mse(qx, torch.ones_like(qx)) + mse(qxf, torch.zeros_like(qxf)) +
                        mse(qs, torch.ones_like(qs)) + mse(qsf, torch.zeros_like(qsf)))
            od.zero_grad()
            ld.backward()
            od.step()
            if step % 25 == 0:
                run.log(step, loss=cyc.item(), loss_g=lg.item(), loss_d=ld.item())
            if run.out_of_time():
                break
        gen = lambda s: torch.tanh(G(s))
    with torch.no_grad():
        if a.model == "pix2pix":
            G.eval()
        outs = torch.cat([gen(onehot(yte[i:i + 16])) for i in range(0, len(yte), 16)])
        l1 = ((outs - xte).abs().mean() / 2).item()                            # in 0-1 units
        chance = ((xtr.mean(0, keepdim=True) - xte).abs().mean() / 2).item()
    save_grid(torch.cat([outs[:8], xte[:8]]).mean(1, keepdim=True), run.dir / "samples.png", nrow=8)
    conv = loss_decreased(run)
    ok = conv and l1 < chance
    run.finish("pass" if ok else "fail", "converged, closer to the real image than the mean image" if ok else
               ("reconstruction loss did not decrease" if not conv else "not below mean-image L1"),
               "val L1 (0-1)", l1, chance, f"{len(xtr)} train / {len(xte)} val frames; steps {step}")


if __name__ == "__main__":
    main()
