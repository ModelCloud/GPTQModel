# Copyright 2025 ModelCloud
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# -- do not touch
import os


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# -- end do not touch


from eora_calibration_data_construction import construct_ARC, construct_c4, construct_mmlu

from gptqmodel import CalibrationConfig, GPTQModel  # noqa: E402
from gptqmodel.adapter.adapter import Lora  # noqa: E402


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("src", help="Reference checkpoint path or Hub ID")
    parser.add_argument("dataset", choices=["c4", "arc", "mmlu"])
    parser.add_argument("--packed", required=True, help="Packed GPTQ checkpoint path or Hub ID")
    parser.add_argument("--dst", required=True, help="Local adapter output directory")
    parser.add_argument("--rank", required=True, type=int)
    args = parser.parse_args()

    eora = Lora(path=args.dst, rank=args.rank)

    if args.dataset == "c4":
        calibration_dataset = construct_c4()
    elif args.dataset == "arc":
        calibration_dataset = construct_ARC()
    elif args.dataset == "mmlu":
        calibration_dataset = construct_mmlu()
    else:
        raise NotImplementedError


    # eora generation and save in one step
    GPTQModel.adapter.generate(
        adapter=eora,
        src=args.src,
        packed=args.packed,
        calibration=CalibrationConfig(dataset=calibration_dataset),
    )

