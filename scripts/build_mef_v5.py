from pathlib import Path

src = Path("scripts/mef_v4_campaign.py").read_text()
dst = Path("scripts/mef_v5_campaign.py")

if dst.exists():
    raise SystemExit("V5 script already exists; refusing overwrite")

start = src.index("ARMS=")
end = src.index("\ndef block", start)

src = src[:start] + """ARMS={
    'CNF':('cn',True,False),
    'V5L':('cn',True,False),
    'V5F':('cn',True,False),
    'V5LF':('cn',True,False),
}""" + src[end:]

src = src.replace(
    "super().__init__(); kind,",
    "super().__init__(); self.arm=arm; kind,",
    1
)

anchor = "        self.register_buffer('mean',"

assert anchor in src

src = src.replace(anchor, """        if arm in ('V5F','V5LF'):
            import math
            filters=[]
            for u in range(8):
                for v in range(8):
                    if u+v == 0:
                        continue
                    basis=torch.empty(8,8)
                    for i in range(8):
                        for j in range(8):
                            basis[i,j]=(
                                math.cos(math.pi*(2*i+1)*u/16)
                                * math.cos(math.pi*(2*j+1)*v/16)
                                * (0.353553 if u==0 else 0.5)
                                * (0.353553 if v==0 else 0.5)
                            )
                    filters.append(basis)
            self.register_buffer(
                'dct_filters',
                torch.stack(filters)[:,None]
            )
            self.freq=nn.Sequential(
                block(63,64,1),
                block(64,64)
            )
            self.freq_proj=nn.Conv2d(64,64,1)
            nn.init.zeros_(self.freq_proj.weight)
            nn.init.zeros_(self.freq_proj.bias)

        if arm in ('V5L','V5LF'):
            self.local_strength=nn.Parameter(
                torch.tensor(-2.0)
            )

""" + anchor, 1)

anchor = "        y=self.stem((rgb-self.mean)/self.std);fs=[]"

assert anchor in src

src = src.replace(anchor, """        if self.arm in ('V5L','V5LF'):
            lum=(rgb[:,0:1]*.299
                 +rgb[:,1:2]*.587
                 +rgb[:,2:3]*.114)

            local=F.avg_pool2d(
                lum*valid,63,1,31,
                count_include_pad=False
            )

            support=F.avg_pool2d(
                valid,63,1,31,
                count_include_pad=False
            )

            local=local/support.clamp_min(1e-4)

            global_lum=(
                (lum*valid).sum((2,3),keepdim=True)
                /valid.sum((2,3),keepdim=True).clamp_min(1)
            )

            correction=(
                global_lum/local.clamp_min(.05)
            ).clamp(.5,2.)

            corrected=(rgb*correction).clamp(0,1)
            strength=torch.sigmoid(self.local_strength)

            rgb=(
                rgb+strength*(corrected-rgb)*valid
            ).clamp(0,1)

""" + anchor, 1)

anchor = "            if self.attn:\n                # Bounded"

assert anchor in src

src = src.replace(anchor, """            if self.arm in ('V5F','V5LF'):
                gray=(x[:,0:1]*.299
                      +x[:,1:2]*.587
                      +x[:,2:3]*.114)

                coeff=F.conv2d(
                    gray*valid,
                    self.dct_filters,
                    stride=8
                )

                coeff=torch.log1p(coeff.abs()*16)
                freq=self.freq(coeff)
                r=r+up(self.freq_proj(freq),r)

""" + anchor, 1)

src = src.replace(
    "runs/mef_v4_campaign",
    "runs/mef_v5_campaign"
)

src = src.replace(
    "MEF_V4_RESULTS_UPLOAD.zip",
    "MEF_V5_RESULTS_UPLOAD.zip"
)

src = src.replace(
    "Development-only V4",
    "Development-only V5"
)

compile(src,str(dst),"exec")
dst.write_text(src)

print("CREATED:",dst)
print("Python syntax validation: PASS")
