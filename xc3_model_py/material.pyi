from typing import ClassVar

from xc3_model_py import ImageTexture, MaterialAnimations, Models, Techniques
from xc3_model_py.shader_database import (
    OutputExpr,
    OutputExprXyz,
    Parameter,
    ShaderProgram,
    Value,
)

class Material:
    name: str
    flags: MaterialFlags
    render_flags: int
    state_flags: StateFlags
    color: list[float]
    unk_param1: list[float] | None
    unk_param2: list[float] | None
    textures: list[Texture]
    alt_textures: list[Texture] | None
    alpha_test: Texture | None
    work_values: list[float]
    variables: list[MaterialVariable]
    work_callbacks: list[WorkCallback]
    alpha_test_ref: float
    texture_anim_group_index: int
    color_anim_group_index: int
    variable_anim_group_index: int
    plane_matrix_anim_group_index: int
    shader: ShaderProgram | None
    techniques: list[MaterialTechnique]
    parameters: MaterialParameters
    unk4_legacy: list[int]
    m_unks2: int
    gbuffer_flags: int
    fur_params: FurShellParams | None

    def __init__(
        self,
        name: str,
        flags: MaterialFlags,
        render_flags: int,
        state_flags: StateFlags,
        color: list[float],
        unk_param1: list[float] | None,
        unk_param2: list[float] | None,
        textures: list[Texture],
        alt_textures: list[Texture] | None,
        work_values: list[float],
        variables: list[MaterialVariable],
        work_callbacks: list[tuple[int, int]],
        alpha_test_ref: float,
        texture_anim_group_index: int,
        color_anim_group_index: int,
        variable_anim_group_index: int,
        plane_matrix_anim_group_index: int,
        techniques: list[MaterialTechnique],
        parameters: MaterialParameters,
        unk4_legacy: list[int],
        m_unks2: int,
        gbuffer_flags: int,
        alpha_test: Texture | None,
        shader: ShaderProgram | None,
        fur_params: FurShellParams | None,
    ) -> None: ...
    def output_assignments(
        self, models: Models, textures: list[ImageTexture], current_frame: float
    ) -> OutputAssignments: ...
    def parameters(
        self,
        material_animations: MaterialAnimations | None,
        unks1_2_3: list[float] | None,
        techniques: Techniques,
        current_frame: float,
    ) -> MaterialParameters: ...
    def alpha_texture_channel_index(self) -> int: ...

class MaterialTechnique:
    technique_index: int
    technique_type: MaterialTechniqueType
    flags: MaterialTechniqueFlags
    material_texture_count: int

    def __init__(
        self,
        technique_index: int,
        technique_type: MaterialTechniqueType,
        flags: MaterialTechniqueFlags,
        material_texture_count: int,
    ) -> None: ...

class MaterialTechniqueFlags:
    use_work_buffer: bool

    def __init__(self, use_work_buffer: bool) -> None: ...

class MaterialFlags:
    unk1: bool
    unk2: bool
    alpha_mask: bool
    separate_mask: bool
    unk5: bool
    unk6: bool
    unk7: bool
    unk8: bool
    unk9: bool
    fur: bool
    unk11: int
    fur_shells: bool
    unk: int

    def __init__(
        self,
        unk1: bool,
        unk2: bool,
        alpha_mask: bool,
        separate_mask: bool,
        unk5: bool,
        unk6: bool,
        unk7: bool,
        unk8: bool,
        unk9: bool,
        fur: bool,
        unk11: int,
        fur_shells: bool,
        unk: int,
    ) -> None: ...

class MaterialTechniqueType:
    Opaque: ClassVar[MaterialTechniqueType]
    Translucent: ClassVar[MaterialTechniqueType]
    Unk2: ClassVar[MaterialTechniqueType]
    Unk3: ClassVar[MaterialTechniqueType]
    LightPrepass: ClassVar[MaterialTechniqueType]
    Unk5: ClassVar[MaterialTechniqueType]
    Masked: ClassVar[MaterialTechniqueType]
    GBufferLast: ClassVar[MaterialTechniqueType]
    Refraction: ClassVar[MaterialTechniqueType]
    GBufferBlend: ClassVar[MaterialTechniqueType]

class StateFlags:
    depth_write_mode: int
    blend_mode: BlendMode
    cull_mode: CullMode
    unk4: int
    stencil_value: StencilValue
    stencil_mode: StencilMode
    depth_func: DepthFunc
    color_write_mode: int

class BlendMode:
    Disabled: ClassVar[BlendMode]
    Blend: ClassVar[BlendMode]
    Unk2: ClassVar[BlendMode]
    Multiply: ClassVar[BlendMode]
    MultiplyInverted: ClassVar[BlendMode]
    Add: ClassVar[BlendMode]
    Disabled2: ClassVar[BlendMode]

class CullMode:
    Back: ClassVar[CullMode]
    Front: ClassVar[CullMode]
    Disabled: ClassVar[CullMode]
    Unk3: ClassVar[CullMode]

class StencilValue:
    Unk0: ClassVar[StencilValue]
    Unk1: ClassVar[StencilValue]
    Unk4: ClassVar[StencilValue]
    Unk5: ClassVar[StencilValue]
    Unk8: ClassVar[StencilValue]
    Unk9: ClassVar[StencilValue]
    Unk12: ClassVar[StencilValue]
    Unk16: ClassVar[StencilValue]
    Unk20: ClassVar[StencilValue]
    Unk33: ClassVar[StencilValue]
    Unk37: ClassVar[StencilValue]
    Unk39: ClassVar[StencilValue]
    Unk41: ClassVar[StencilValue]
    Unk49: ClassVar[StencilValue]
    Unk65: ClassVar[StencilValue]
    Unk97: ClassVar[StencilValue]
    Unk105: ClassVar[StencilValue]
    Unk128: ClassVar[StencilValue]

class StencilMode:
    Unk0: ClassVar[StencilMode]
    Unk1: ClassVar[StencilMode]
    Unk2: ClassVar[StencilMode]
    Unk4: ClassVar[StencilMode]
    Unk6: ClassVar[StencilMode]
    Unk7: ClassVar[StencilMode]
    Unk8: ClassVar[StencilMode]
    Unk9: ClassVar[StencilMode]
    Unk12: ClassVar[StencilMode]
    Unk13: ClassVar[StencilMode]

class ColorWriteMode:
    Unk0: ClassVar[ColorWriteMode]
    Unk1: ClassVar[ColorWriteMode]
    Unk2: ClassVar[ColorWriteMode]
    Unk3: ClassVar[ColorWriteMode]
    Unk5: ClassVar[ColorWriteMode]
    Unk6: ClassVar[ColorWriteMode]
    Unk9: ClassVar[ColorWriteMode]
    Unk10: ClassVar[ColorWriteMode]
    Unk11: ClassVar[ColorWriteMode]
    Unk12: ClassVar[ColorWriteMode]

class DepthFunc:
    Disabled: ClassVar[DepthFunc]
    LessEqual: ClassVar[DepthFunc]
    Equal: ClassVar[DepthFunc]

class MaterialParameters:
    material_color: list[float]
    tex_matrix: list[list[float]] | None
    work_float4: list[list[float]] | None
    work_color: list[list[float]] | None
    alpha_info: list[float]
    dp_rat: list[list[float]] | None
    projection_tex_matrix: list[list[float]] | None
    material_ambient: list[list[float]] | None
    material_specular: list[list[float]] | None
    dt_work: list[list[float]] | None
    mdl_param: list[list[float]] | None
    aa_map: list[list[float]] | None
    ava_skin: list[list[float]] | None

    def __init__(
        self,
        material_color: list[float],
        tex_matrix: list[list[float]] | None,
        work_float4: list[list[float]] | None,
        work_color: list[list[float]] | None,
        alpha_info: list[float],
        dp_rat: list[list[float]] | None,
        projection_tex_matrix: list[list[float]] | None,
        material_ambient: list[list[float]] | None,
        material_specular: list[list[float]] | None,
        dt_work: list[list[float]] | None,
        mdl_param: list[list[float]] | None,
        aa_map: list[list[float]] | None,
        ava_skin: list[list[float]] | None,
    ) -> None: ...
    def get_parameter(
        self, parameter: Parameter, exprs: list[OutputExpr]
    ) -> float | None: ...

class Texture:
    image_texture_index: int
    mipmap_sampler_index: int
    sampler_index: int

    def __init__(
        self, image_texture_index: int, mipmap_sampler_index: int, sampler_index: int
    ) -> None: ...

class MaterialVariable:
    var_type: int
    param: int
    work_value_index: int

    def __init__(self, var_type: int, param: int, work_value_index: int) -> None: ...

class WorkCallback:
    callback_type: WorkCallbackType
    value: int

    def __init__(self, callback_type: WorkCallbackType, value: int) -> None: ...

class WorkCallbackType:
    MatxView: ClassVar[WorkCallbackType]
    EmissiveTime: ClassVar[WorkCallbackType]
    RgbTime: ClassVar[WorkCallbackType]
    RTime: ClassVar[WorkCallbackType]
    AccRgb1: ClassVar[WorkCallbackType]
    AccRgb2: ClassVar[WorkCallbackType]
    AccRgb3: ClassVar[WorkCallbackType]
    AccRgb4: ClassVar[WorkCallbackType]
    AccMulRgb1: ClassVar[WorkCallbackType]
    AccMulRgb2: ClassVar[WorkCallbackType]
    AccMulRgb3: ClassVar[WorkCallbackType]
    AccMulRgb4: ClassVar[WorkCallbackType]
    AccVal1: ClassVar[WorkCallbackType]
    AccVal2: ClassVar[WorkCallbackType]
    AccVal3: ClassVar[WorkCallbackType]
    AccVal4: ClassVar[WorkCallbackType]
    AccMulVal1: ClassVar[WorkCallbackType]
    AccMulVal2: ClassVar[WorkCallbackType]
    AccMulVal3: ClassVar[WorkCallbackType]
    AccMulVal4: ClassVar[WorkCallbackType]
    WaterFog: ClassVar[WorkCallbackType]
    MatxInvView: ClassVar[WorkCallbackType]
    FurShader: ClassVar[WorkCallbackType]
    CalcBloom: ClassVar[WorkCallbackType]
    CalcColor: ClassVar[WorkCallbackType]
    OutLineVal: ClassVar[WorkCallbackType]
    ToonId: ClassVar[WorkCallbackType]
    VolumeTest: ClassVar[WorkCallbackType]
    BaseColor: ClassVar[WorkCallbackType]
    BaseVal: ClassVar[WorkCallbackType]
    TransVal: ClassVar[WorkCallbackType]
    CalcPrjView: ClassVar[WorkCallbackType]
    CalcPrjChgView: ClassVar[WorkCallbackType]
    CalcPrjDefCall: ClassVar[WorkCallbackType]
    CalcPrjAlpha: ClassVar[WorkCallbackType]
    Unk35: ClassVar[WorkCallbackType]
    Unk36: ClassVar[WorkCallbackType]
    Unk38: ClassVar[WorkCallbackType]
    Unk40: ClassVar[WorkCallbackType]
    Unk41: ClassVar[WorkCallbackType]
    Unk42: ClassVar[WorkCallbackType]
    Unk43: ClassVar[WorkCallbackType]
    Unk45: ClassVar[WorkCallbackType]
    Unk46: ClassVar[WorkCallbackType]
    Unk47: ClassVar[WorkCallbackType]
    Unk48: ClassVar[WorkCallbackType]
    Unk58: ClassVar[WorkCallbackType]
    Unk50: ClassVar[WorkCallbackType]
    Unk51: ClassVar[WorkCallbackType]

class FurShellParams:
    instance_count: int
    view_distance: float
    shell_width: float
    y_offset: float
    alpha: float

    def __init__(
        self,
        instance_count: int,
        view_distance: float,
        shell_width: float,
        y_offset: float,
        alpha: float,
    ) -> None: ...

class OutputAssignments:
    output_assignments: list[OutputAssignment]
    outline_width: Value | None
    discard_condition: int | None
    exprs: list[OutputExpr]
    exprs_xyz: list[OutputExprXyz]

    def mat_id(self) -> int | None: ...

class OutputAssignment:
    x: int | None
    y: int | None
    z: int | None
    w: int | None
    xyz: int | None
