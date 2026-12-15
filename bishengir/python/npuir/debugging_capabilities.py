# Copyright 2025 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch


class IntermediateTensor:
    @staticmethod
    def __get_instruction(id: int):
        match id:
            case 1:
                return "vmul"
            case 2:
                return "vadd"
            case _:
                return "UNKNOWN"
        pass

    @staticmethod
    def __get_type(id: int):
        match id:
            case 1:
                return "f16"
            case 2:
                return "f32"
            case _:
                return "UNKNOWN"
        pass

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __str__(self):
        result: str = "{\n"

        shape = self.tensor.shape
        result += f"shape={shape},\n"

        numel = shape.numel()
        i = 0
        while (i + 8) < numel:
            size = int(self.tensor[i])
            if size == 0:
                break
            typeId = self.tensor[i + 1]
            instructionId = self.tensor[i + 2]
            i += 8

            result += (
                f"instruction={IntermediateTensor.__get_instruction(instructionId)}\n"
            )
            result += (
                f"data (size={size}, type={IntermediateTensor.__get_type(typeId)})="
                + "["
            )

            index = 0
            for j in range(i, i + size):
                value = self.tensor[j]
                result = result + f"{value},"
                index += 1
            result += "]\n\n"

            i += size
        result = result + "}"
        return result


# How to use
# size = (64 * 8,)
# size2 = (64 * 8 * 16,)

# x = torch.full(size, 2.0, device=DEVICE)
# y = torch.full(size, 3.0, device=DEVICE)
# z = torch.full(size, 4.0, device=DEVICE)
# # UB probe tensor result
# prob = torch.full(size2, 0.0, device=DEVICE)

# output_torch = x * y + z
# # kernel execution
# output_triton = mul_add(x, y, z, prob)
# torch.npu.synchronize()

# reader = IntermediateReader(prob)
# print(f"prob={reader}")
