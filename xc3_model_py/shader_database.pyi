import builtins
from typing import ClassVar

class ShaderDatabase:
    @staticmethod
    def from_file(path: str) -> ShaderDatabase: ...

class ShaderProgram:
    output_exprs: dict[str, int]
    outline_width: Value | None
    discard_condition: int | None
    exprs: list[OutputExpr]
    output_exprs_xyz: dict[str, int]
    exprs_xyz: list[OutputExprXyz]

class OutputExpr:
    def func(self) -> OutputExprFunc | None: ...
    def value(self) -> Value | None: ...

class OutputExprFunc:
    op: Operation
    args: list[int]

class Value:
    def int(self) -> builtins.int | None: ...
    def uint(self) -> builtins.int | None: ...
    def float(self) -> builtins.float | None: ...
    def bool(self) -> builtins.bool | None: ...
    def parameter(self) -> Parameter | None: ...
    def texture(self) -> Texture | None: ...
    def attribute(self) -> Attribute | None: ...

class Parameter:
    name: str
    field: str
    index: int | None
    index2: int | None
    channel: str | None

    def __init__(
        self,
        name: str,
        field: str,
        index: int | None,
        index2: int | None,
        channel: str | None,
    ) -> None: ...

class Texture:
    name: str
    channel: str | None
    texcoords: list[int]

class Attribute:
    name: str
    channel: str | None

class Operation:
    Unk: ClassVar[Operation]
    Mix: ClassVar[Operation]
    Mul: ClassVar[Operation]
    Div: ClassVar[Operation]
    Add: ClassVar[Operation]
    Sub: ClassVar[Operation]
    Fma: ClassVar[Operation]
    MulRatio: ClassVar[Operation]
    AddNormalX: ClassVar[Operation]
    AddNormalY: ClassVar[Operation]
    Overlay: ClassVar[Operation]
    Overlay2: ClassVar[Operation]
    OverlayRatio: ClassVar[Operation]
    Power: ClassVar[Operation]
    Min: ClassVar[Operation]
    Max: ClassVar[Operation]
    Clamp: ClassVar[Operation]
    Abs: ClassVar[Operation]
    Fresnel: ClassVar[Operation]
    Sqrt: ClassVar[Operation]
    TexMatrix: ClassVar[Operation]
    TexParallaxX: ClassVar[Operation]
    TexParallaxY: ClassVar[Operation]
    ReflectX: ClassVar[Operation]
    ReflectY: ClassVar[Operation]
    ReflectZ: ClassVar[Operation]
    Floor: ClassVar[Operation]
    Select: ClassVar[Operation]
    Equal: ClassVar[Operation]
    NotEqual: ClassVar[Operation]
    Less: ClassVar[Operation]
    Greater: ClassVar[Operation]
    LessEqual: ClassVar[Operation]
    GreaterEqual: ClassVar[Operation]
    Dot4: ClassVar[Operation]
    NormalMapX: ClassVar[Operation]
    NormalMapY: ClassVar[Operation]
    NormalMapZ: ClassVar[Operation]
    NormalMapIntensityX: ClassVar[Operation]
    NormalMapIntensityY: ClassVar[Operation]
    NormalMapIntensityZ: ClassVar[Operation]
    MonochromeX: ClassVar[Operation]
    MonochromeY: ClassVar[Operation]
    MonochromeZ: ClassVar[Operation]
    Negate: ClassVar[Operation]
    FurInstanceAlpha: ClassVar[Operation]
    Float: ClassVar[Operation]
    Int: ClassVar[Operation]
    Uint: ClassVar[Operation]
    Truncate: ClassVar[Operation]
    FloatBitsToInt: ClassVar[Operation]
    FloatBitsToUint: ClassVar[Operation]
    IntBitsToFloat: ClassVar[Operation]
    UintBitsToFloat: ClassVar[Operation]
    InverseSqrt: ClassVar[Operation]
    Not: ClassVar[Operation]
    LeftShift: ClassVar[Operation]
    RightShift: ClassVar[Operation]
    And: ClassVar[Operation]
    Or: ClassVar[Operation]
    BitAnd: ClassVar[Operation]
    BitOr: ClassVar[Operation]
    BitXor: ClassVar[Operation]
    PartialDerivativeX: ClassVar[Operation]
    PartialDerivativeY: ClassVar[Operation]
    Exp2: ClassVar[Operation]
    Log2: ClassVar[Operation]
    Sin: ClassVar[Operation]
    Cos: ClassVar[Operation]
    NormalizeX: ClassVar[Operation]
    NormalizeY: ClassVar[Operation]
    NormalizeZ: ClassVar[Operation]
    MatMulPointProjX: ClassVar[Operation]
    MatMulPointProjY: ClassVar[Operation]
    MatMulPointProjZ: ClassVar[Operation]
    MatMulPointProjW: ClassVar[Operation]
    MatMulPointInstanceX: ClassVar[Operation]
    MatMulPointInstanceY: ClassVar[Operation]
    MatMulPointInstanceZ: ClassVar[Operation]
    MatMulVectorInstanceX: ClassVar[Operation]
    MatMulVectorInstanceY: ClassVar[Operation]
    MatMulVectorInstanceZ: ClassVar[Operation]
    SkinVectorX: ClassVar[Operation]
    SkinVectorY: ClassVar[Operation]
    SkinVectorZ: ClassVar[Operation]
    SkinPointX: ClassVar[Operation]
    SkinPointY: ClassVar[Operation]
    SkinPointZ: ClassVar[Operation]
    IsNaN: ClassVar[Operation]
    ValInfIntensityX: ClassVar[Operation]
    ValInfIntensityY: ClassVar[Operation]
    ValInfIntensityZ: ClassVar[Operation]

class OutputExprXyz:
    def func(self) -> OutputExprFuncXyz | None: ...
    def value(self) -> ValueXyz | None: ...

class ValueXyz:
    def texture(self) -> TextureXyz | None: ...
    def float(
        self,
    ) -> tuple[builtins.float, builtins.float, builtins.float] | None: ...
    def attribute(self) -> AttributeXyz | None: ...
    def parameter(self) -> ParameterXyz | None: ...

class OutputExprFuncXyz:
    op: OperationXyz
    args: list[int]
    channel: ChannelXyz | None

class OperationXyz:
    Unk: ClassVar[OperationXyz]
    Mix: ClassVar[OperationXyz]
    Mul: ClassVar[OperationXyz]
    Div: ClassVar[OperationXyz]
    Add: ClassVar[OperationXyz]
    Sub: ClassVar[OperationXyz]
    Fma: ClassVar[OperationXyz]
    MulRatio: ClassVar[OperationXyz]
    Overlay: ClassVar[OperationXyz]
    Overlay2: ClassVar[OperationXyz]
    OverlayRatio: ClassVar[OperationXyz]
    Power: ClassVar[OperationXyz]
    Min: ClassVar[OperationXyz]
    Max: ClassVar[OperationXyz]
    Clamp: ClassVar[OperationXyz]
    Abs: ClassVar[OperationXyz]
    Fresnel: ClassVar[OperationXyz]
    Sqrt: ClassVar[OperationXyz]
    Reflect: ClassVar[OperationXyz]
    Floor: ClassVar[OperationXyz]
    Select: ClassVar[OperationXyz]
    Equal: ClassVar[OperationXyz]
    NotEqual: ClassVar[OperationXyz]
    Less: ClassVar[OperationXyz]
    Greater: ClassVar[OperationXyz]
    LessEqual: ClassVar[OperationXyz]
    GreaterEqual: ClassVar[OperationXyz]
    NormalMap: ClassVar[OperationXyz]
    NormalMapIntensity: ClassVar[OperationXyz]
    Monochrome: ClassVar[OperationXyz]
    Negate: ClassVar[OperationXyz]
    Float: ClassVar[OperationXyz]
    Int: ClassVar[OperationXyz]
    Uint: ClassVar[OperationXyz]
    Truncate: ClassVar[OperationXyz]
    FloatBitsToInt: ClassVar[OperationXyz]
    FloatBitsToUint: ClassVar[OperationXyz]
    IntBitsToFloat: ClassVar[OperationXyz]
    UintBitsToFloat: ClassVar[OperationXyz]
    InverseSqrt: ClassVar[OperationXyz]
    Not: ClassVar[OperationXyz]
    LeftShift: ClassVar[OperationXyz]
    RightShift: ClassVar[OperationXyz]
    Exp2: ClassVar[OperationXyz]
    Log2: ClassVar[OperationXyz]
    Sin: ClassVar[OperationXyz]
    Cos: ClassVar[OperationXyz]
    Normalize: ClassVar[OperationXyz]
    SkinVector: ClassVar[OperationXyz]
    SkinPoint: ClassVar[OperationXyz]
    ValInfIntensity: ClassVar[OperationXyz]

class TextureXyz:
    name: str
    channel: ChannelXyz | None
    texcoords: list[int]

class AttributeXyz:
    name: str
    channel: ChannelXyz | None

class ParameterXyz:
    name: str
    field: str
    index: int | None
    index2: int | None
    channel: ChannelXyz | None

class ChannelXyz:
    Xyz: ClassVar[ChannelXyz]
    X: ClassVar[ChannelXyz]
    Y: ClassVar[ChannelXyz]
    Z: ClassVar[ChannelXyz]
    W: ClassVar[ChannelXyz]
