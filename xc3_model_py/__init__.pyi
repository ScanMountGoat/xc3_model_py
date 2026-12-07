from typing import ClassVar

import numpy

from xc3_model_py.skinning import Skinning

from . import animation, collision, material, monolib, shader_database, skinning, vertex

def load_model(
    wimdo_path: str, shader_database: shader_database.ShaderDatabase | None
) -> ModelRoot: ...
def load_model_legacy(
    camdo_path, shader_database: shader_database.ShaderDatabase | None
) -> ModelRoot: ...
def load_map(
    wismhd: str,
    shader_database: shader_database.ShaderDatabase | None,
    part_id: int | None,
) -> list[MapRoot]: ...
def load_animations(anim_path: str) -> list[animation.Animation]: ...
def load_collisions(idcm_path: str) -> collision.CollisionMeshes: ...
def decode_images_png(
    images: list[ImageTexture], flip_vertical: bool
) -> list[bytes]: ...
def decode_images_rgbaf32(images: list[ImageTexture]) -> list[numpy.ndarray]: ...
def encode_images_rgba8(images: list[EncodeSurfaceRgba8Args]) -> list[ImageTexture]: ...
def encode_images_rgbaf32(
    images: list[EncodeSurfaceRgba32FloatArgs],
) -> list[ImageTexture]: ...

class Xc3ModelError(Exception):
    pass

class ModelRoot:
    models: Models
    buffers: vertex.ModelBuffers
    image_textures: list[ImageTexture]
    skeleton: Skeleton | None

    def __init__(
        self,
        models: Models,
        buffers: vertex.ModelBuffers,
        image_textures: list[ImageTexture],
        skeleton: Skeleton | None,
    ) -> None: ...
    def save_images_rgba8(
        self, folder: str, prefix: str, ext: str, flip_vertical: bool
    ) -> list[str]: ...
    def to_mxmd_model(self, mxmd: Mxmd, msrd: Msrd) -> tuple[Mxmd, Msrd]: ...

class MapRoot:
    groups: list[ModelGroup]
    image_textures: list[ImageTexture]
    label: str

    def __init__(
        self, groups: list[ModelGroup], image_textures: list[ImageTexture], label: str
    ) -> None: ...
    def save_images_rgba8(
        self, folder: str, prefix: str, ext: str, flip_vertical: bool
    ) -> list[str]: ...

class ModelGroup:
    models: list[Models]
    buffers: list[vertex.ModelBuffers]

    def __init__(
        self, models: list[Models], buffers: list[vertex.ModelBuffers]
    ) -> None: ...

class Models:
    models: list[Model]
    materials: list[material.Material]
    samplers: list[Sampler]
    skinning: Skinning | None
    morph_controller_names: list[str]
    animation_morph_names: list[str]
    material_animations: MaterialAnimations | None
    max_xyz: list[float]
    min_xyz: list[float]
    lod_data: LodData | None
    unks1_2_3: list[float] | None
    techniques: Techniques

    def __init__(
        self,
        models: list[Model],
        materials: list[material.Material],
        samplers: list[Sampler],
        material_animations: MaterialAnimations | None,
        max_xyz: list[float],
        min_xyz: list[float],
        morph_controller_names: list[str],
        animation_morph_names: list[str],
        skinning: Skinning | None,
        lod_data: LodData | None,
        unks1_2_3: list[float] | None,
        techniques: Techniques,
    ) -> None: ...

class Model:
    meshes: list[Mesh]
    instances: numpy.ndarray
    model_buffers_index: int
    max_xyz: list[float]
    min_xyz: list[float]
    bounding_radius: float

    def __init__(
        self,
        meshes: list[Mesh],
        instances: numpy.ndarray,
        model_buffers_index: int,
        max_xyz: list[float],
        min_xyz: list[float],
        bounding_radius: float,
    ) -> None: ...

class Mesh:
    vertex_buffer_index: int
    index_buffer_index: int
    index_buffer_index2: int
    material_index: int
    ext_mesh_index: int | None
    lod_item_index: int | None
    flags1: int
    flags2: int
    base_mesh_index: int | None

    def __init__(
        self,
        vertex_buffer_index: int,
        index_buffer_index: int,
        index_buffer_index2: int,
        material_index: int,
        flags1: int,
        flags2: int,
        lod_item_index: int | None,
        ext_mesh_index: int | None,
        base_mesh_index: int | None,
    ) -> None: ...

class LodData:
    unk1: int
    items: list[LodItem]
    groups: list[LodGroup]

    def __init__(
        self, unk1: int, items: list[LodItem], groups: list[LodGroup]
    ) -> None: ...

class LodItem:
    unk2: float
    index: int

    def __init__(self, unk2: float, index: int) -> None: ...

class LodGroup:
    base_lod_index: int
    lod_count: int

    def __init__(self, base_lod_index: int, lod_count: int) -> None: ...

class Techniques:
    pass

class MaterialAnimations:
    groups: list[MaterialAnimGroup]

class MaterialAnimGroup:
    entries: list[MaterialAnimEntry]

class MaterialAnimEntry:
    tracks: list[MaterialAnimTrack]
    work_value_index: int

class MaterialAnimTrack:
    flags: MaterialAnimTrackFlags
    track_type: MaterialAnimTrackType
    work_value_index: int
    keys: list[MaterialAnimKey]
    frame_start: int
    frame_end: int

class MaterialAnimTrackFlags:
    pass

class MaterialAnimTrackType:
    ScaleU: ClassVar[MaterialAnimTrackType]
    ScaleV: ClassVar[MaterialAnimTrackType]
    TranslateU: ClassVar[MaterialAnimTrackType]
    TranslateV: ClassVar[MaterialAnimTrackType]
    RotateDeg: ClassVar[MaterialAnimTrackType]
    WorkFloat: ClassVar[MaterialAnimTrackType]
    MatRecord0: ClassVar[MaterialAnimTrackType]
    MatRecord1: ClassVar[MaterialAnimTrackType]
    MatRecord2: ClassVar[MaterialAnimTrackType]
    MatRecord3: ClassVar[MaterialAnimTrackType]
    MatRecord4: ClassVar[MaterialAnimTrackType]
    MatRecord5: ClassVar[MaterialAnimTrackType]
    Unk12: ClassVar[MaterialAnimTrackType]
    Unk13: ClassVar[MaterialAnimTrackType]

class MaterialAnimKey:
    out_tangent: float
    in_tangent: float
    value: float
    frame: int
    flags: MaterialAnimKeyFlags

class MaterialAnimKeyFlags:
    pass

class Skeleton:
    bones: list[Bone]

    def __init__(self, bones: list[Bone]) -> None: ...
    def model_space_transforms(self) -> numpy.ndarray: ...

class Bone:
    name: str
    transform: Transform
    parent_index: int | None

    def __init__(
        self, name: str, transform: Transform, parent_index: int | None
    ) -> None: ...

class ImageTexture:
    name: str | None
    usage: TextureUsage | None
    width: int
    height: int
    depth: int
    view_dimension: ViewDimension
    image_format: ImageFormat
    mipmap_count: int
    image_data: bytes

    def __init__(
        self,
        width: int,
        height: int,
        depth: int,
        view_dimension: ViewDimension,
        image_format: ImageFormat,
        mipmap_count: int,
        image_data: bytes,
        name: str | None,
        usage: TextureUsage | None,
    ) -> None: ...
    @staticmethod
    def from_dds(
        dds: Dds, name: str | None, usage: TextureUsage | None
    ) -> ImageTexture: ...

class TextureUsage:
    Unk0: ClassVar[TextureUsage]
    Temp: ClassVar[TextureUsage]
    Unk6: ClassVar[TextureUsage]
    Nrm: ClassVar[TextureUsage]
    Unk13: ClassVar[TextureUsage]
    WavePlus: ClassVar[TextureUsage]
    Col: ClassVar[TextureUsage]
    Unk8: ClassVar[TextureUsage]
    Alp: ClassVar[TextureUsage]
    Unk: ClassVar[TextureUsage]
    Unk21: ClassVar[TextureUsage]
    Alp2: ClassVar[TextureUsage]
    Col2: ClassVar[TextureUsage]
    Unk11: ClassVar[TextureUsage]
    Unk9: ClassVar[TextureUsage]
    Alp3: ClassVar[TextureUsage]
    Nrm2: ClassVar[TextureUsage]
    Col3: ClassVar[TextureUsage]
    Unk3: ClassVar[TextureUsage]
    Unk2: ClassVar[TextureUsage]
    Unk20: ClassVar[TextureUsage]
    Unk17: ClassVar[TextureUsage]
    F01: ClassVar[TextureUsage]
    Unk4: ClassVar[TextureUsage]
    Unk7: ClassVar[TextureUsage]
    Unk15: ClassVar[TextureUsage]
    Temp2: ClassVar[TextureUsage]
    Unk14: ClassVar[TextureUsage]
    Col4: ClassVar[TextureUsage]
    Alp4: ClassVar[TextureUsage]
    Unk12: ClassVar[TextureUsage]
    Unk18: ClassVar[TextureUsage]
    Unk19: ClassVar[TextureUsage]
    Unk5: ClassVar[TextureUsage]
    Unk10: ClassVar[TextureUsage]
    VolTex: ClassVar[TextureUsage]
    Unk16: ClassVar[TextureUsage]
    Unk22: ClassVar[TextureUsage]
    Unk23: ClassVar[TextureUsage]
    Unk24: ClassVar[TextureUsage]
    Unk25: ClassVar[TextureUsage]
    Unk26: ClassVar[TextureUsage]
    Unk27: ClassVar[TextureUsage]
    Unk28: ClassVar[TextureUsage]
    Unk29: ClassVar[TextureUsage]
    Unk30: ClassVar[TextureUsage]
    Unk31: ClassVar[TextureUsage]

class ViewDimension:
    D2: ClassVar[ViewDimension]
    D3: ClassVar[ViewDimension]
    Cube: ClassVar[ViewDimension]

class ImageFormat:
    R8Unorm: ClassVar[ImageFormat]
    R8G8B8A8Unorm: ClassVar[ImageFormat]
    R4G4B4A4Unorm: ClassVar[ImageFormat]
    R16G16B16A16Float: ClassVar[ImageFormat]
    BC1Unorm: ClassVar[ImageFormat]
    BC2Unorm: ClassVar[ImageFormat]
    BC3Unorm: ClassVar[ImageFormat]
    BC4Unorm: ClassVar[ImageFormat]
    BC5Unorm: ClassVar[ImageFormat]
    BC56UFloat: ClassVar[ImageFormat]
    BC7Unorm: ClassVar[ImageFormat]
    B8G8R8A8Unorm: ClassVar[ImageFormat]

class EncodeSurfaceRgba32FloatArgs:
    width: int
    height: int
    depth: int
    view_dimension: ViewDimension
    image_format: ImageFormat
    mipmaps: bool
    data: numpy.ndarray
    name: str | None
    usage: TextureUsage | None

    def __init__(
        self,
        width: int,
        height: int,
        depth: int,
        view_dimension: ViewDimension,
        image_format: ImageFormat,
        mipmaps: bool,
        data: numpy.ndarray,
        name: str | None,
        usage: TextureUsage | None,
    ) -> None: ...
    def encode(self) -> ImageTexture: ...

class EncodeSurfaceRgba8Args:
    width: int
    height: int
    depth: int
    view_dimension: ViewDimension
    image_format: ImageFormat
    mipmaps: bool
    data: bytes
    name: str | None
    usage: TextureUsage | None

    def __init__(
        self,
        width: int,
        height: int,
        depth: int,
        view_dimension: ViewDimension,
        image_format: ImageFormat,
        mipmaps: bool,
        data: bytes,
        name: str | None,
        usage: TextureUsage | None,
    ) -> None: ...
    def encode(self) -> ImageTexture: ...

class Dds:
    @staticmethod
    def from_file(path: str) -> Dds: ...
    def save(self, path: str): ...

class Sampler:
    address_mode_u: AddressMode
    address_mode_v: AddressMode
    address_mode_w: AddressMode
    min_filter: FilterMode
    mag_filter: FilterMode
    mip_filter: FilterMode
    mipmaps: bool
    lod_bias: float

    def __init__(
        self,
        address_mode_u: AddressMode,
        address_mode_v: AddressMode,
        address_mode_w: AddressMode,
        min_filter: FilterMode,
        mag_filter: FilterMode,
        mip_filter: FilterMode,
        mipmaps: bool,
        lod_bias: float,
    ) -> None: ...

class AddressMode:
    ClampToEdge: ClassVar[AddressMode]
    Repeat: ClassVar[AddressMode]
    MirrorRepeat: ClassVar[AddressMode]

class FilterMode:
    Nearest: ClassVar[FilterMode]
    Linear: ClassVar[FilterMode]

class Mxmd:
    @staticmethod
    def from_file(path: str) -> Mxmd: ...
    def save(self, path: str): ...

class Msrd:
    @staticmethod
    def from_file(path: str) -> Msrd: ...
    def save(self, path: str): ...

class Transform:
    translation: list[float]
    rotation: list[float]
    scale: list[float]

    def __init__(
        self, translation: list[float], rotation: list[float], scale: list[float]
    ) -> None: ...
