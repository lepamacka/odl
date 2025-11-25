import torch
from torch import nn, fft
import torch.nn.functional as F
import numpy as np
from torchtyping import TensorType
import time
from cryofat.utils import quaternion_rotate


class Renderer(nn.Module):
    def __init__(
            self, 
            pixel_width: float,                   # pixel width (Ångström)
            sidelength: int,                      # pixels in image side
            ctf_pad: int,                         # padding for CTF oversample
            num_residues: int,                    # number of amino residues 
            elec_vec: TensorType["num_residues"], # electrons per residue 
            std_vec: TensorType["num_residues"],  # std dev per residue
            spherical_aberration: float,          # spherical aberration (mm)
            amplitude_contrast_ratio: float,      # amplitude contrast ratio 
            defocus: float,                       # negative defocus (Ångström)
            electron_energy: float,               # electron energy (keV)
            init_scale: float,                    # initial scale of projections
            init_bias: float,                     # initial bias of projections
            learn_proj_params: bool,              # learn scale and bias
        ):
        super().__init__()

        self.ctf = CTF(
            pixel_width=pixel_width,
            sidelength=sidelength,
            ctf_pad=ctf_pad,
            spherical_aberration=spherical_aberration,
            amplitude_contrast_ratio=amplitude_contrast_ratio,
            defocus=defocus,
            electron_energy=electron_energy,
        )

        # self.pad_fac = 2
        # self.register_buffer("zero_image", torch.zeros((1, 1, sidelength, sidelength)))
        # t = torch.linspace(
        #     -pixel_width*(sidelength-1)/2, 
        #     pixel_width*(sidelength-1)/2, 
        #     sidelength//self.pad_fac,
        # )

        t = torch.linspace(
            -pixel_width*(sidelength-1)/2, 
            pixel_width*(sidelength-1)/2, 
            sidelength,
        )
        self.register_buffer("plane", t.repeat(2, 1).T.repeat(num_residues, 1, 1))
        self.register_buffer("elec_vec_sqrt", torch.sqrt(elec_vec))
        self.register_buffer("std_fac", 1./(2.*(std_vec**2)))
        self.register_buffer("std_fac_div_sqrt", (self.std_fac/np.pi).sqrt())
        self.register_buffer("init_scale", torch.tensor(init_scale))
        self.register_buffer("init_bias", torch.tensor(init_bias))
        if learn_proj_params:
            self.register_parameter("scale", nn.Parameter(torch.tensor(1.)))
            self.register_parameter("bias", nn.Parameter(torch.tensor(0.)))  
        else:
            self.register_buffer("scale", torch.tensor(1.))
            self.register_buffer("bias", torch.tensor(0.)) 

    def forward(
            self,
            confs: TensorType["B", "N", 3],
            rots: TensorType["B", "Q", 3, 3] | TensorType["B", "Q", 4] | None,
            shifts: TensorType["B", "Q", 2] | None, # None PLACEHOLDER
        ) -> TensorType["B", "Q", "R", "R"]:
        if rots is None:
            posed_confs = confs
        elif rots.ndim == 4:
            posed_confs = self._pose_mat(confs, rots, shifts)
        elif rots.ndim == 3:
            posed_confs = self._pose_quat(confs, rots, shifts)
        else:
            raise ValueError(f"Renderer got rots with {rots.ndim = }")
        return self.project(posed_confs)

    def project(
            self,
            posed_confs: TensorType["B", "Q", "N", 3],
        ) -> TensorType["B", "Q", "R", "R"]:
        res = torch.square(self.plane - posed_confs[..., None, :2])
        res = torch.einsum('bqnki, n -> bqnki', res, self.std_fac)
        res = torch.exp(-res)
        res = torch.einsum('bqnki, n -> bqnki', res, self.elec_vec_sqrt)
        res = torch.einsum('bqnki, n -> bqnki', res, self.std_fac_div_sqrt)
        out = torch.einsum('bqnk, bqnl -> bqlk', res[..., 0], res[..., 1]) # IMG XY FLIP
        # tmp = torch.einsum('bqnk, bqnl -> bqlk', res[..., 0], res[..., 1]) # IMG XY FLIP
        # out = self.zero_image.expand(tmp.shape[0], tmp.shape[1], -1, -1).clone()
        # out[..., out.shape[2]//2-out.shape[2]//(2*self.pad_fac):out.shape[2]//2+out.shape[2]//(2*self.pad_fac), out.shape[3]//2-out.shape[3]//(2*self.pad_fac):out.shape[3]//2+out.shape[3]//(2*self.pad_fac)] += tmp
        out = self.ctf(out)
        out = (out - self.init_bias) / self.init_scale
        out = (out - self.bias) / self.scale
        return out
    
    def _pose_mat(
            self,
            confs: TensorType["B", "N", 3],
            rotmats: TensorType["B", "Q", 3, 3],
            shifts: TensorType["B", "Q", 2] | None, # None PLACEHOLDER
        ) -> TensorType["B", "Q", "N", 3]:
        posed_confs = torch.einsum('bqij, bnj -> bqni', rotmats, confs)
        if shifts is not None:
            posed_confs[..., :2] += shifts
        return posed_confs

    def _pose_quat(
            self,
            confs: TensorType["B", "N", 3],
            quats: TensorType["B", "Q", 4],
            shifts: TensorType["B", "Q", 2] | None, # None PLACEHOLDER
        ) -> TensorType["B", "Q", "N", 3]:
        posed_confs = quaternion_rotate(quats, confs.unsqueeze(1))
        if shifts is not None:
            posed_confs[..., :2] += shifts
        return posed_confs
    

if __name__ == "__main__":

    print("\nRunning test of renderer.py.\n")
    
    dtype = torch.float32

    print(f"The test will use {dtype} as torch.dtype.\n")

    pixel_width = 1.
    sidelength = 256
    ctf_pad = 0
    num_residues = 214
    blob_size = 2.
    spherical_aberration = 2.7 
    amplitude_contrast_ratio = 0.06
    defocus = 20000.
    electron_energy = 300.
    batch_size = 128
    learn_proj_params = False
    init_scale = 1.
    init_bias = 0.

    if dtype == torch.float16:
        dtype_fac = 2
    elif dtype == torch.float32:
        dtype_fac = 4
    else:
        dtype_fac = 8
    if torch.cuda.is_available():
        test_gpu = True
        mem_tot = torch.cuda.get_device_properties(0).total_memory
        margin_fac = 8
        mem_factor = margin_fac * max(
            dtype_fac * batch_size * (sidelength + 2 * ctf_pad) ** 2,
            2 * dtype_fac * batch_size * num_residues * sidelength,
        )
        sample_exp = 0
        while mem_tot > mem_factor * 2 ** (sample_exp + 1):
            sample_exp += 1
        if sample_exp == 0:
            print("Not enough VRAM available to run meaningful GPU test.\n")
            test_gpu = False
        else:
            num_smp = 2 ** sample_exp
    else:
        test_gpu = False
        num_smp = 2 ** 10
    max_mem = 2 * dtype_fac * num_smp * batch_size * num_residues * sidelength / 2 ** 30

    elec_vec = 0. + torch.randint(10, 100, size=(num_residues,))
    std_vec = 1. + torch.rand(size=(num_residues,))
    confs = torch.randn((batch_size, num_residues, 3), dtype=dtype)
    rots = torch.randn((batch_size, num_smp, 3, 3), dtype=dtype)
    # shifts = torch.randn((batch_size, num_smp, 2), dtype=dtype)
    shifts = None

    print(f"Batch size is:         {batch_size}")
    print(f"Number of samples is:  {num_smp}")
    print(f"Number of residues is: {num_residues}")
    print(f"Image resolution is:   ({sidelength}, {sidelength})\n")

    print(
        "Data tensor of conformations has shape:     ",
        f"{tuple(confs.shape)}",
    )
    print(
        "Data tensor of rotation matrices has shape: ",
        f"{tuple(rots.shape)}",
    )
    if shifts is not None:
        print(
            "Data tensor of shift vectors has shape:     ",
            f"{tuple(shifts.shape)}\n",
        )

    print(
        "Output tensor of projected images will have shape: ",
        f"{(batch_size, num_smp, sidelength, sidelength)}\n",
    )

    print(
        "The largest temporary tensor for computations will require ~",
        f"{max_mem:.1f}GB\n",
    )

    renderer = Renderer(
        pixel_width=pixel_width, 
        sidelength=sidelength, 
        ctf_pad=ctf_pad,
        num_residues=num_residues, 
        elec_vec=elec_vec,
        std_vec=std_vec,
        spherical_aberration=spherical_aberration,
        amplitude_contrast_ratio=amplitude_contrast_ratio,
        defocus=defocus,
        electron_energy=electron_energy,
        init_scale=init_scale,
        init_bias=init_bias,
        learn_proj_params=learn_proj_params,
    ).to(dtype=dtype)

    print("Starting CPU test...")
    
    t0 = time.perf_counter()
    
    proj_cpu = renderer.forward(confs, rots, shifts)

    t1 = time.perf_counter()

    print(f"Finished, projections took {t1-t0:.2f} seconds on CPU.\n")

    print(
        "Output tensor of projected images has shape: ",
        f"{proj_cpu.shape}\n",
    )

    if test_gpu:
        print("Transferring data tensors to GPU...")

        confs = confs.to(device='cuda')
        rots = rots.to(device='cuda')
        if shifts is not None:
            shifts = shifts.to(device='cuda')

        t2 = time.perf_counter()

        print(f"Finished, transfer took {t2-t1:.2f} seconds.\n")

        renderer.to(device='cuda')

        print("Starting GPU test...")

        t3 = time.perf_counter()

        proj_gpu = renderer.forward(confs, rots, shifts)

        t4 = time.perf_counter()

        print(f"Finished, projections took {t4-t3:.2f} seconds on GPU. \n")
    else:
        print("CUDA is not available for GPU test. \n")
    
    print("Successful test of renderer.py")

class ProjectionOperator(Operator):
    def __init__(
            self, 
            space: DiscretizedSpace,
            num_residues: int,                    # number of amino residues 
            elec_vec: TensorType["num_residues"], # electrons per residue 
            std_vec: TensorType["num_residues"],  # std dev per residue
            init_scale: float,                    # initial scale of projections
            init_bias: float,                     # initial bias of projections
            learn_proj_params: bool,              # learn scale and bias
        ):
        super().__init__()

        t = torch.linspace(
            -pixel_width*(sidelength-1)/2, 
            pixel_width*(sidelength-1)/2, 
            sidelength,
        )
        self.register_buffer("plane", t.repeat(2, 1).T.repeat(num_residues, 1, 1))
        self.register_buffer("elec_vec_sqrt", torch.sqrt(elec_vec))
        self.register_buffer("std_fac", 1./(2.*(std_vec**2)))
        self.register_buffer("std_fac_div_sqrt", (self.std_fac/np.pi).sqrt())
        self.register_buffer("init_scale", torch.tensor(init_scale))
        self.register_buffer("init_bias", torch.tensor(init_bias))
        if learn_proj_params:
            self.register_parameter("scale", nn.Parameter(torch.tensor(1.)))
            self.register_parameter("bias", nn.Parameter(torch.tensor(0.)))  
        else:
            self.register_buffer("scale", torch.tensor(1.))
            self.register_buffer("bias", torch.tensor(0.)) 

    def forward(
            self,
            confs: TensorType["B", "N", 3],
            rots: TensorType["B", "Q", 3, 3] | TensorType["B", "Q", 4] | None,
            shifts: TensorType["B", "Q", 2] | None, # None PLACEHOLDER
        ) -> TensorType["B", "Q", "R", "R"]:
        if rots is None:
            posed_confs = confs
        elif rots.ndim == 4:
            posed_confs = self._pose_mat(confs, rots, shifts)
        elif rots.ndim == 3:
            posed_confs = self._pose_quat(confs, rots, shifts)
        else:
            raise ValueError(f"Renderer got rots with {rots.ndim = }")
        return self.project(posed_confs)

    def project(
            self,
            posed_confs: TensorType["B", "Q", "N", 3],
        ) -> TensorType["B", "Q", "R", "R"]:
        res = torch.square(self.plane - posed_confs[..., None, :2])
        res = torch.einsum('bqnki, n -> bqnki', res, self.std_fac)
        res = torch.exp(-res)
        res = torch.einsum('bqnki, n -> bqnki', res, self.elec_vec_sqrt)
        res = torch.einsum('bqnki, n -> bqnki', res, self.std_fac_div_sqrt)
        out = torch.einsum('bqnk, bqnl -> bqlk', res[..., 0], res[..., 1]) # IMG XY FLIP
        return out
    
    def _pose_mat(
            self,
            confs: TensorType["B", "N", 3],
            rotmats: TensorType["B", "Q", 3, 3],
            shifts: TensorType["B", "Q", 2] | None, # None PLACEHOLDER
        ) -> TensorType["B", "Q", "N", 3]:
        posed_confs = torch.einsum('bqij, bnj -> bqni', rotmats, confs)
        if shifts is not None:
            posed_confs[..., :2] += shifts
        return posed_confs

    def _pose_quat(
            self,
            confs: TensorType["B", "N", 3],
            quats: TensorType["B", "Q", 4],
            shifts: TensorType["B", "Q", 2] | None, # None PLACEHOLDER
        ) -> TensorType["B", "Q", "N", 3]:
        posed_confs = quaternion_rotate(quats, confs.unsqueeze(1))
        if shifts is not None:
            posed_confs[..., :2] += shifts
        return posed_confs
    

if __name__ == "__main__":
    pass

