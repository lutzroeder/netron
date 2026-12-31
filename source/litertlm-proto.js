
export const litert = {};

litert.lm = {};

litert.lm.proto = {};

litert.lm.proto.PromptAffixes = class PromptAffixes {

    static decode(reader, length) {
        const message = new litert.lm.proto.PromptAffixes();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.prefix = reader.string();
                    break;
                case 2:
                    message.suffix = reader.string();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.PromptAffixes.prototype.prefix = "";
litert.lm.proto.PromptAffixes.prototype.suffix = "";

litert.lm.proto.Channel = class Channel {

    static decode(reader, length) {
        const message = new litert.lm.proto.Channel();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.channel_name = reader.string();
                    break;
                case 2:
                    message.start = reader.string();
                    break;
                case 3:
                    message.end = reader.string();
                    break;
                case 4:
                    message.is_reasoning_channel = reader.bool();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.Channel.prototype.channel_name = "";
litert.lm.proto.Channel.prototype.start = "";
litert.lm.proto.Channel.prototype.end = "";
litert.lm.proto.Channel.prototype.is_reasoning_channel = false;

litert.lm.proto.PromptTemplates = class PromptTemplates {

    static decode(reader, length) {
        const message = new litert.lm.proto.PromptTemplates();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.user = litert.lm.proto.PromptAffixes.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.model = litert.lm.proto.PromptAffixes.decode(reader, reader.uint32());
                    break;
                case 3:
                    message.system = litert.lm.proto.PromptAffixes.decode(reader, reader.uint32());
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.PromptTemplates.prototype.user = null;
litert.lm.proto.PromptTemplates.prototype.model = null;
litert.lm.proto.PromptTemplates.prototype.system = null;

litert.lm.proto.ToolCallConfig = class ToolCallConfig {

    get syntax_config() {
        litert.lm.proto.ToolCallConfig.syntax_configSet = litert.lm.proto.ToolCallConfig.syntax_configSet || new Set(["regex_syntax", "fc_syntax", "json_syntax"]);
        return Object.keys(this).find((key) => litert.lm.proto.ToolCallConfig.syntax_configSet.has(key) && this[key] !== null);
    }

    static decode(reader, length) {
        const message = new litert.lm.proto.ToolCallConfig();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.fence_start = reader.string();
                    break;
                case 2:
                    message.fence_end = reader.string();
                    break;
                case 3:
                    message.regex_syntax = litert.lm.proto.ToolCallConfig.RegexSyntax.decode(reader, reader.uint32());
                    break;
                case 4:
                    message.fc_syntax = litert.lm.proto.ToolCallConfig.FcSyntax.decode(reader, reader.uint32());
                    break;
                case 5:
                    message.json_syntax = litert.lm.proto.ToolCallConfig.JsonSyntax.decode(reader, reader.uint32());
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.ToolCallConfig.prototype.fence_start = "";
litert.lm.proto.ToolCallConfig.prototype.fence_end = "";

litert.lm.proto.ToolCallConfig.RegexSyntax = class RegexSyntax {

    static decode(reader, length) {
        const message = new litert.lm.proto.ToolCallConfig.RegexSyntax();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.tool_call_regex = reader.string();
                    break;
                case 2:
                    message.argument_regex = reader.string();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.ToolCallConfig.RegexSyntax.prototype.tool_call_regex = "";
litert.lm.proto.ToolCallConfig.RegexSyntax.prototype.argument_regex = "";

litert.lm.proto.ToolCallConfig.FcSyntax = class FcSyntax {

    static decode(reader, length) {
        const message = new litert.lm.proto.ToolCallConfig.FcSyntax();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.escape_tag = reader.string();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.ToolCallConfig.FcSyntax.prototype.escape_tag = "";

litert.lm.proto.ToolCallConfig.JsonSyntax = class JsonSyntax {

    static decode(reader, length) {
        const message = new litert.lm.proto.ToolCallConfig.JsonSyntax();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.payload_marker = reader.string();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.ToolCallConfig.JsonSyntax.prototype.payload_marker = "";

litert.lm.proto.TextContentConfig = class TextContentConfig {

    static decode(reader, length) {
        const message = new litert.lm.proto.TextContentConfig();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.start = reader.string();
                    break;
                case 2:
                    message.end = reader.string();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.TextContentConfig.prototype.start = "";
litert.lm.proto.TextContentConfig.prototype.end = "";

litert.lm.proto.VisionFrontendConfig = class VisionFrontendConfig {

    get frontend() {
        litert.lm.proto.VisionFrontendConfig.frontendSet = litert.lm.proto.VisionFrontendConfig.frontendSet || new Set(["pixtral", "radio"]);
        return Object.keys(this).find((key) => litert.lm.proto.VisionFrontendConfig.frontendSet.has(key) && this[key] !== null);
    }

    static decode(reader, length) {
        const message = new litert.lm.proto.VisionFrontendConfig();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.pixtral = litert.lm.proto.VisionFrontendConfig.PixtralImage.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.radio = litert.lm.proto.VisionFrontendConfig.RadioImage.decode(reader, reader.uint32());
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.VisionFrontendConfig.PixtralImage = class PixtralImage {

    constructor() {
        this.buckets = [];
    }

    static decode(reader, length) {
        const message = new litert.lm.proto.VisionFrontendConfig.PixtralImage();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.buckets.push(litert.lm.proto.VisionFrontendConfig.PixtralImage.Bucket.decode(reader, reader.uint32()));
                    break;
                case 2:
                    message.pad_to_bucket = reader.bool();
                    break;
                case 3:
                    message.longest_edge = reader.int32();
                    break;
                case 4:
                    message.patch_size = reader.int32();
                    break;
                case 5:
                    message.spatial_merge_size = reader.int32();
                    break;
                case 6:
                    message.image_token_id = reader.int32();
                    break;
                case 7:
                    message.image_break_token_id = reader.int32();
                    break;
                case 8:
                    message.image_end_token_id = reader.int32();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.VisionFrontendConfig.PixtralImage.prototype.pad_to_bucket = false;
litert.lm.proto.VisionFrontendConfig.PixtralImage.prototype.longest_edge = 0;
litert.lm.proto.VisionFrontendConfig.PixtralImage.prototype.patch_size = 0;
litert.lm.proto.VisionFrontendConfig.PixtralImage.prototype.spatial_merge_size = 0;
litert.lm.proto.VisionFrontendConfig.PixtralImage.prototype.image_token_id = 0;
litert.lm.proto.VisionFrontendConfig.PixtralImage.prototype.image_break_token_id = 0;
litert.lm.proto.VisionFrontendConfig.PixtralImage.prototype.image_end_token_id = 0;

litert.lm.proto.VisionFrontendConfig.PixtralImage.Bucket = class Bucket {

    static decode(reader, length) {
        const message = new litert.lm.proto.VisionFrontendConfig.PixtralImage.Bucket();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.height = reader.int32();
                    break;
                case 2:
                    message.width = reader.int32();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.VisionFrontendConfig.PixtralImage.Bucket.prototype.height = 0;
litert.lm.proto.VisionFrontendConfig.PixtralImage.Bucket.prototype.width = 0;

litert.lm.proto.VisionFrontendConfig.RadioImage = class RadioImage {

    static decode(reader, length) {
        const message = new litert.lm.proto.VisionFrontendConfig.RadioImage();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.tile_size = reader.int32();
                    break;
                case 2:
                    message.patch_size = reader.int32();
                    break;
                case 3:
                    message.downsample_ratio = reader.double();
                    break;
                case 4:
                    message.min_tiles = reader.int32();
                    break;
                case 5:
                    message.max_tiles = reader.int32();
                    break;
                case 6:
                    message.use_thumbnail = reader.bool();
                    break;
                case 7:
                    message.start_token_id = reader.int32();
                    break;
                case 8:
                    message.context_token_id = reader.int32();
                    break;
                case 9:
                    message.end_token_id = reader.int32();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.VisionFrontendConfig.RadioImage.prototype.tile_size = 0;
litert.lm.proto.VisionFrontendConfig.RadioImage.prototype.patch_size = 0;
litert.lm.proto.VisionFrontendConfig.RadioImage.prototype.downsample_ratio = 0;
litert.lm.proto.VisionFrontendConfig.RadioImage.prototype.min_tiles = 0;
litert.lm.proto.VisionFrontendConfig.RadioImage.prototype.max_tiles = 0;
litert.lm.proto.VisionFrontendConfig.RadioImage.prototype.use_thumbnail = false;
litert.lm.proto.VisionFrontendConfig.RadioImage.prototype.start_token_id = 0;
litert.lm.proto.VisionFrontendConfig.RadioImage.prototype.context_token_id = 0;
litert.lm.proto.VisionFrontendConfig.RadioImage.prototype.end_token_id = 0;

litert.lm.proto.LlmMetadata = class LlmMetadata {

    constructor() {
        this.stop_tokens = [];
        this.channels = [];
    }

    static decode(reader, length) {
        const message = new litert.lm.proto.LlmMetadata();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.start_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.stop_tokens.push(litert.lm.proto.TokenUnion.decode(reader, reader.uint32()));
                    break;
                case 3:
                    message.prompt_templates = litert.lm.proto.PromptTemplates.decode(reader, reader.uint32());
                    break;
                case 4:
                    message.sampler_params = litert.lm.proto.SamplerParameters.decode(reader, reader.uint32());
                    break;
                case 5:
                    message.max_num_tokens = reader.int32();
                    break;
                case 6:
                    message.llm_model_type = litert.lm.proto.LlmModelType.decode(reader, reader.uint32());
                    break;
                case 7:
                    message.jinja_prompt_template = reader.string();
                    break;
                case 8:
                    message.channels.push(litert.lm.proto.Channel.decode(reader, reader.uint32()));
                    break;
                case 9:
                    message.suppress_tokens = litert.lm.proto.TokenIds.decode(reader, reader.uint32());
                    break;
                case 10:
                    message.kv_cache_init_value = reader.int64();
                    break;
                case 11:
                    message.supports_thinking = reader.bool();
                    break;
                case 12:
                    message.supports_function_calling = reader.bool();
                    break;
                case 13:
                    message.pad_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 14:
                    message.min_runtime_version = reader.string();
                    break;
                case 15:
                    message.tool_call_config = litert.lm.proto.ToolCallConfig.decode(reader, reader.uint32());
                    break;
                case 16:
                    message.text_content_config = litert.lm.proto.TextContentConfig.decode(reader, reader.uint32());
                    break;
                case 17:
                    message.vision_frontend_config = litert.lm.proto.VisionFrontendConfig.decode(reader, reader.uint32());
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.LlmMetadata.prototype.start_token = null;
litert.lm.proto.LlmMetadata.prototype.prompt_templates = null;
litert.lm.proto.LlmMetadata.prototype.sampler_params = null;
litert.lm.proto.LlmMetadata.prototype.max_num_tokens = 0;
litert.lm.proto.LlmMetadata.prototype.llm_model_type = null;
litert.lm.proto.LlmMetadata.prototype.jinja_prompt_template = "";
litert.lm.proto.LlmMetadata.prototype.suppress_tokens = null;
litert.lm.proto.LlmMetadata.prototype.kv_cache_init_value = 0n;
litert.lm.proto.LlmMetadata.prototype.supports_thinking = false;
litert.lm.proto.LlmMetadata.prototype.supports_function_calling = false;
litert.lm.proto.LlmMetadata.prototype.pad_token = null;
litert.lm.proto.LlmMetadata.prototype.min_runtime_version = "";
litert.lm.proto.LlmMetadata.prototype.tool_call_config = null;
litert.lm.proto.LlmMetadata.prototype.text_content_config = null;
litert.lm.proto.LlmMetadata.prototype.vision_frontend_config = null;

litert.lm.proto.LlmMetadata.TfLiteModelType = {
    "TF_LITE_MODEL_TYPE_UNSPECIFIED": 0,
    "TF_LITE_PREFILL_DECODE": 1,
    "TF_LITE_EMBEDDER": 2,
    "TF_LITE_PER_LAYER_EMBEDDER": 3,
    "TF_LITE_AUX": 4,
    "TF_LITE_AUDIO_ENCODER_HW": 5,
    "TF_LITE_END_OF_AUDIO": 6,
    "TF_LITE_VISION_ADAPTER": 7,
    "TF_LITE_VISION_ENCODER": 8,
    "TF_LITE_AUDIO_FRONTEND": 9,
    "TF_LITE_AUDIO_ADAPTER": 10,
    "TF_LITE_ARTISAN_TEXT_DECODER": 11,
    "TF_LITE_END_OF_VISION": 12,
    "TF_LITE_MTP_DRAFTER": 13,
    "TF_LITE_MTP_AUX": 14
};

litert.lm.proto.LlmModelType = class LlmModelType {

    get model_type() {
        litert.lm.proto.LlmModelType.model_typeSet = litert.lm.proto.LlmModelType.model_typeSet || new Set(["generic_model", "gemma3n", "function_gemma", "gemma3", "qwen3", "qwen2p5", "gemma4", "fast_vlm", "lfm2", "minicpm5", "minicpmv4", "qwen4"]);
        return Object.keys(this).find((key) => litert.lm.proto.LlmModelType.model_typeSet.has(key) && this[key] !== null);
    }

    static decode(reader, length) {
        const message = new litert.lm.proto.LlmModelType();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.generic_model = litert.lm.proto.GenericModel.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.gemma3n = litert.lm.proto.Gemma3N.decode(reader, reader.uint32());
                    break;
                case 3:
                    message.function_gemma = litert.lm.proto.FunctionGemma.decode(reader, reader.uint32());
                    break;
                case 4:
                    message.gemma3 = litert.lm.proto.Gemma3.decode(reader, reader.uint32());
                    break;
                case 5:
                    message.qwen3 = litert.lm.proto.Qwen3.decode(reader, reader.uint32());
                    break;
                case 7:
                    message.qwen2p5 = litert.lm.proto.Qwen2p5.decode(reader, reader.uint32());
                    break;
                case 8:
                    message.gemma4 = litert.lm.proto.Gemma4.decode(reader, reader.uint32());
                    break;
                case 9:
                    message.fast_vlm = litert.lm.proto.FastVlm.decode(reader, reader.uint32());
                    break;
                case 11:
                    message.lfm2 = litert.lm.proto.Lfm2.decode(reader, reader.uint32());
                    break;
                case 12:
                    message.minicpm5 = litert.lm.proto.MiniCPM5.decode(reader, reader.uint32());
                    break;
                case 13:
                    message.minicpmv4 = litert.lm.proto.MiniCpmV4.decode(reader, reader.uint32());
                    break;
                case 14:
                    message.qwen4 = litert.lm.proto.Qwen4.decode(reader, reader.uint32());
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.NormalizationConfig = class NormalizationConfig {

    constructor() {
        this.mean = [];
        this.std = [];
    }

    static decode(reader, length) {
        const message = new litert.lm.proto.NormalizationConfig();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.mean = reader.floats(message.mean, tag);
                    break;
                case 2:
                    message.std = reader.floats(message.std, tag);
                    break;
                case 3:
                    message.rescale_factor = reader.float();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.NormalizationConfig.prototype.rescale_factor = 0;

litert.lm.proto.GenericModel = class GenericModel {

    static decode(reader, length) {
        const message = new litert.lm.proto.GenericModel();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 3:
                    message.image_enabled = reader.bool();
                    break;
                case 4:
                    message.audio_enabled = reader.bool();
                    break;
                case 5:
                    message.delimiter_regex = reader.string();
                    break;
                case 6:
                    message.image_token_regex = reader.string();
                    break;
                case 7:
                    message.audio_token_regex = reader.string();
                    break;
                case 8:
                    message.image_tensor_height = reader.int32();
                    break;
                case 9:
                    message.image_tensor_width = reader.int32();
                    break;
                case 10:
                    message.patch_width = reader.int32();
                    break;
                case 11:
                    message.patch_height = reader.int32();
                    break;
                case 12:
                    message.max_num_patches = reader.int32();
                    break;
                case 13:
                    message.pooling_kernel_size = reader.int32();
                    break;
                case 42:
                    message.emit_positions = reader.bool();
                    break;
                case 43:
                    message.merge_patches = reader.bool();
                    break;
                case 44:
                    message.normalization_config = litert.lm.proto.NormalizationConfig.decode(reader, reader.uint32());
                    break;
                case 14:
                    message.start_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 15:
                    message.end_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 16:
                    message.image_prefix = reader.string();
                    break;
                case 17:
                    message.image_suffix = reader.string();
                    break;
                case 18:
                    message.add_image_end = reader.bool();
                    break;
                case 19:
                    message.skip_mel_spectrogram_extraction = reader.bool();
                    break;
                case 20:
                    message.audio_sample_rate_hz = reader.int32();
                    break;
                case 21:
                    message.audio_num_channels = reader.int32();
                    break;
                case 22:
                    message.audio_frame_length = reader.int32();
                    break;
                case 23:
                    message.audio_hop_length = reader.int32();
                    break;
                case 24:
                    message.audio_fft_length = reader.int32();
                    break;
                case 25:
                    message.audio_input_scale = reader.float();
                    break;
                case 26:
                    message.audio_pre_emphasis_factor = reader.float();
                    break;
                case 27:
                    message.audio_num_mel_bins = reader.int32();
                    break;
                case 28:
                    message.audio_mel_low_hz = reader.float();
                    break;
                case 29:
                    message.audio_mel_high_hz = reader.float();
                    break;
                case 30:
                    message.audio_mel_floor = reader.float();
                    break;
                case 31:
                    message.audio_normalize_mel = reader.bool();
                    break;
                case 32:
                    message.audio_add_floor_to_mel_before_log = reader.bool();
                    break;
                case 33:
                    message.audio_semicausal_padding = reader.bool();
                    break;
                case 34:
                    message.audio_non_zero_hanning = reader.bool();
                    break;
                case 35:
                    message.audio_periodic_hanning = reader.bool();
                    break;
                case 36:
                    message.audio_fft_padding_type = reader.int32();
                    break;
                case 37:
                    message.start_of_audio_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 38:
                    message.end_of_audio_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 39:
                    message.audio_prefix = reader.string();
                    break;
                case 40:
                    message.audio_suffix = reader.string();
                    break;
                case 41:
                    message.add_audio_end = reader.bool();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.GenericModel.prototype.image_enabled = false;
litert.lm.proto.GenericModel.prototype.audio_enabled = false;
litert.lm.proto.GenericModel.prototype.delimiter_regex = "";
litert.lm.proto.GenericModel.prototype.image_token_regex = "";
litert.lm.proto.GenericModel.prototype.audio_token_regex = "";
litert.lm.proto.GenericModel.prototype.image_tensor_height = 0;
litert.lm.proto.GenericModel.prototype.image_tensor_width = 0;
litert.lm.proto.GenericModel.prototype.patch_width = 0;
litert.lm.proto.GenericModel.prototype.patch_height = 0;
litert.lm.proto.GenericModel.prototype.max_num_patches = 0;
litert.lm.proto.GenericModel.prototype.pooling_kernel_size = 0;
litert.lm.proto.GenericModel.prototype.emit_positions = false;
litert.lm.proto.GenericModel.prototype.merge_patches = false;
litert.lm.proto.GenericModel.prototype.normalization_config = null;
litert.lm.proto.GenericModel.prototype.start_of_image_token = null;
litert.lm.proto.GenericModel.prototype.end_of_image_token = null;
litert.lm.proto.GenericModel.prototype.image_prefix = "";
litert.lm.proto.GenericModel.prototype.image_suffix = "";
litert.lm.proto.GenericModel.prototype.add_image_end = false;
litert.lm.proto.GenericModel.prototype.skip_mel_spectrogram_extraction = false;
litert.lm.proto.GenericModel.prototype.audio_sample_rate_hz = 0;
litert.lm.proto.GenericModel.prototype.audio_num_channels = 0;
litert.lm.proto.GenericModel.prototype.audio_frame_length = 0;
litert.lm.proto.GenericModel.prototype.audio_hop_length = 0;
litert.lm.proto.GenericModel.prototype.audio_fft_length = 0;
litert.lm.proto.GenericModel.prototype.audio_input_scale = 0;
litert.lm.proto.GenericModel.prototype.audio_pre_emphasis_factor = 0;
litert.lm.proto.GenericModel.prototype.audio_num_mel_bins = 0;
litert.lm.proto.GenericModel.prototype.audio_mel_low_hz = 0;
litert.lm.proto.GenericModel.prototype.audio_mel_high_hz = 0;
litert.lm.proto.GenericModel.prototype.audio_mel_floor = 0;
litert.lm.proto.GenericModel.prototype.audio_normalize_mel = false;
litert.lm.proto.GenericModel.prototype.audio_add_floor_to_mel_before_log = false;
litert.lm.proto.GenericModel.prototype.audio_semicausal_padding = false;
litert.lm.proto.GenericModel.prototype.audio_non_zero_hanning = false;
litert.lm.proto.GenericModel.prototype.audio_periodic_hanning = false;
litert.lm.proto.GenericModel.prototype.audio_fft_padding_type = 0;
litert.lm.proto.GenericModel.prototype.start_of_audio_token = null;
litert.lm.proto.GenericModel.prototype.end_of_audio_token = null;
litert.lm.proto.GenericModel.prototype.audio_prefix = "";
litert.lm.proto.GenericModel.prototype.audio_suffix = "";
litert.lm.proto.GenericModel.prototype.add_audio_end = false;

litert.lm.proto.Gemma3N = class Gemma3N {

    static decode(reader, length) {
        const message = new litert.lm.proto.Gemma3N();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.start_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.end_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 3:
                    message.image_tensor_height = reader.int32();
                    break;
                case 4:
                    message.image_tensor_width = reader.int32();
                    break;
                case 5:
                    message.start_of_audio_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 6:
                    message.end_of_audio_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.Gemma3N.prototype.start_of_image_token = null;
litert.lm.proto.Gemma3N.prototype.end_of_image_token = null;
litert.lm.proto.Gemma3N.prototype.image_tensor_height = 0;
litert.lm.proto.Gemma3N.prototype.image_tensor_width = 0;
litert.lm.proto.Gemma3N.prototype.start_of_audio_token = null;
litert.lm.proto.Gemma3N.prototype.end_of_audio_token = null;

litert.lm.proto.ConstraintMode = {
    "CONSTRAINT_MODE_UNSPECIFIED": 0,
    "CONSTRAINT_MODE_TEXT_AND_OR": 1,
    "CONSTRAINT_MODE_FUNCTION_CALL_ONLY": 2
};

litert.lm.proto.FftPaddingType = {
    "FFT_PADDING_TYPE_UNSPECIFIED": 0,
    "FFT_PADDING_TYPE_RIGHT": 1,
    "FFT_PADDING_TYPE_CENTER": 2
};

litert.lm.proto.FunctionGemma = class FunctionGemma {

    static decode(reader, length) {
        const message = new litert.lm.proto.FunctionGemma();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 5:
                    message.code_fence_start = reader.string();
                    break;
                case 6:
                    message.code_fence_end = reader.string();
                    break;
                case 7:
                    message.syntax_type = reader.string();
                    break;
                case 8:
                    message.escape_fence_strings = reader.bool();
                    break;
                case 9:
                    message.tool_code_regex = reader.string();
                    break;
                case 10:
                    message.open_quote = reader.string();
                    break;
                case 11:
                    message.close_quote = reader.string();
                    break;
                case 12:
                    message.function_response_start = reader.string();
                    break;
                case 13:
                    message.use_template_for_fc_format = reader.bool();
                    break;
                case 14:
                    message.constraint_mode = reader.int32();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.FunctionGemma.prototype.code_fence_start = "";
litert.lm.proto.FunctionGemma.prototype.code_fence_end = "";
litert.lm.proto.FunctionGemma.prototype.syntax_type = "";
litert.lm.proto.FunctionGemma.prototype.escape_fence_strings = false;
litert.lm.proto.FunctionGemma.prototype.tool_code_regex = "";
litert.lm.proto.FunctionGemma.prototype.open_quote = "";
litert.lm.proto.FunctionGemma.prototype.close_quote = "";
litert.lm.proto.FunctionGemma.prototype.function_response_start = "";
litert.lm.proto.FunctionGemma.prototype.use_template_for_fc_format = false;
litert.lm.proto.FunctionGemma.prototype.constraint_mode = 0;

litert.lm.proto.Gemma3 = class Gemma3 {

    static decode(reader, length) {
        const message = new litert.lm.proto.Gemma3();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.start_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.end_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 3:
                    message.image_tensor_height = reader.int32();
                    break;
                case 4:
                    message.image_tensor_width = reader.int32();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.Gemma3.prototype.start_of_image_token = null;
litert.lm.proto.Gemma3.prototype.end_of_image_token = null;
litert.lm.proto.Gemma3.prototype.image_tensor_height = 0;
litert.lm.proto.Gemma3.prototype.image_tensor_width = 0;

litert.lm.proto.Qwen3 = class Qwen3 {

    static decode(reader, length) {
        const message = new litert.lm.proto.Qwen3();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.code_fence_start = reader.string();
                    break;
                case 2:
                    message.code_fence_end = reader.string();
                    break;
                case 3:
                    message.escape_fence_strings = reader.bool();
                    break;
                case 4:
                    message.tool_code_regex = reader.string();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.Qwen3.prototype.code_fence_start = "";
litert.lm.proto.Qwen3.prototype.code_fence_end = "";
litert.lm.proto.Qwen3.prototype.escape_fence_strings = false;
litert.lm.proto.Qwen3.prototype.tool_code_regex = "";

litert.lm.proto.Qwen2p5 = class Qwen2p5 {

    static decode(reader, length) {
        const message = new litert.lm.proto.Qwen2p5();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.code_fence_start = reader.string();
                    break;
                case 2:
                    message.code_fence_end = reader.string();
                    break;
                case 3:
                    message.escape_fence_strings = reader.bool();
                    break;
                case 4:
                    message.tool_code_regex = reader.string();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.Qwen2p5.prototype.code_fence_start = "";
litert.lm.proto.Qwen2p5.prototype.code_fence_end = "";
litert.lm.proto.Qwen2p5.prototype.escape_fence_strings = false;
litert.lm.proto.Qwen2p5.prototype.tool_code_regex = "";

litert.lm.proto.Gemma4 = class Gemma4 {

    static decode(reader, length) {
        const message = new litert.lm.proto.Gemma4();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.start_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.end_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 15:
                    message.patch_width = reader.int32();
                    break;
                case 16:
                    message.patch_height = reader.int32();
                    break;
                case 17:
                    message.max_num_patches = reader.int32();
                    break;
                case 18:
                    message.pooling_kernel_size = reader.int32();
                    break;
                case 20:
                    message.merge_patches = reader.bool();
                    break;
                case 3:
                    message.start_of_audio_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 4:
                    message.end_of_audio_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 19:
                    message.skip_mel_spectrogram_extraction = reader.bool();
                    break;
                case 5:
                    message.code_fence_start = reader.string();
                    break;
                case 6:
                    message.code_fence_end = reader.string();
                    break;
                case 7:
                    message.syntax_type = reader.string();
                    break;
                case 8:
                    message.escape_fence_strings = reader.bool();
                    break;
                case 9:
                    message.tool_code_regex = reader.string();
                    break;
                case 10:
                    message.open_quote = reader.string();
                    break;
                case 11:
                    message.close_quote = reader.string();
                    break;
                case 12:
                    message.function_response_start = reader.string();
                    break;
                case 14:
                    message.constraint_mode = reader.int32();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.Gemma4.prototype.start_of_image_token = null;
litert.lm.proto.Gemma4.prototype.end_of_image_token = null;
litert.lm.proto.Gemma4.prototype.patch_width = 0;
litert.lm.proto.Gemma4.prototype.patch_height = 0;
litert.lm.proto.Gemma4.prototype.max_num_patches = 0;
litert.lm.proto.Gemma4.prototype.pooling_kernel_size = 0;
litert.lm.proto.Gemma4.prototype.merge_patches = false;
litert.lm.proto.Gemma4.prototype.start_of_audio_token = null;
litert.lm.proto.Gemma4.prototype.end_of_audio_token = null;
litert.lm.proto.Gemma4.prototype.skip_mel_spectrogram_extraction = false;
litert.lm.proto.Gemma4.prototype.code_fence_start = "";
litert.lm.proto.Gemma4.prototype.code_fence_end = "";
litert.lm.proto.Gemma4.prototype.syntax_type = "";
litert.lm.proto.Gemma4.prototype.escape_fence_strings = false;
litert.lm.proto.Gemma4.prototype.tool_code_regex = "";
litert.lm.proto.Gemma4.prototype.open_quote = "";
litert.lm.proto.Gemma4.prototype.close_quote = "";
litert.lm.proto.Gemma4.prototype.function_response_start = "";
litert.lm.proto.Gemma4.prototype.constraint_mode = 0;

litert.lm.proto.FastVlm = class FastVlm {

    static decode(reader, length) {
        const message = new litert.lm.proto.FastVlm();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 3:
                    message.image_tensor_height = reader.int32();
                    break;
                case 4:
                    message.image_tensor_width = reader.int32();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.FastVlm.prototype.image_tensor_height = 0;
litert.lm.proto.FastVlm.prototype.image_tensor_width = 0;

litert.lm.proto.Lfm2 = class Lfm2 {

    constructor() {
        this.normalization_mean = [];
        this.normalization_std = [];
    }

    static decode(reader, length) {
        const message = new litert.lm.proto.Lfm2();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.start_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.end_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 3:
                    message.patch_width = reader.int32();
                    break;
                case 4:
                    message.patch_height = reader.int32();
                    break;
                case 5:
                    message.max_num_patches = reader.int32();
                    break;
                case 6:
                    message.pooling_kernel_size = reader.int32();
                    break;
                case 7:
                    message.image_tensor_height = reader.int32();
                    break;
                case 8:
                    message.image_tensor_width = reader.int32();
                    break;
                case 9:
                    message.normalization_mean = reader.floats(message.normalization_mean, tag);
                    break;
                case 10:
                    message.normalization_std = reader.floats(message.normalization_std, tag);
                    break;
                case 11:
                    message.normalization_rescale_factor = reader.float();
                    break;
                case 12:
                    message.code_fence_start = reader.string();
                    break;
                case 13:
                    message.code_fence_end = reader.string();
                    break;
                case 14:
                    message.escape_fence_strings = reader.bool();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.Lfm2.prototype.start_of_image_token = null;
litert.lm.proto.Lfm2.prototype.end_of_image_token = null;
litert.lm.proto.Lfm2.prototype.patch_width = 0;
litert.lm.proto.Lfm2.prototype.patch_height = 0;
litert.lm.proto.Lfm2.prototype.max_num_patches = 0;
litert.lm.proto.Lfm2.prototype.pooling_kernel_size = 0;
litert.lm.proto.Lfm2.prototype.image_tensor_height = 0;
litert.lm.proto.Lfm2.prototype.image_tensor_width = 0;
litert.lm.proto.Lfm2.prototype.normalization_rescale_factor = 0;
litert.lm.proto.Lfm2.prototype.code_fence_start = "";
litert.lm.proto.Lfm2.prototype.code_fence_end = "";
litert.lm.proto.Lfm2.prototype.escape_fence_strings = false;

litert.lm.proto.MiniCPM5 = class MiniCPM5 {

    static decode(reader, length) {
        const message = new litert.lm.proto.MiniCPM5();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.code_fence_start = reader.string();
                    break;
                case 2:
                    message.code_fence_end = reader.string();
                    break;
                case 3:
                    message.escape_fence_strings = reader.bool();
                    break;
                case 4:
                    message.tool_code_regex = reader.string();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.MiniCPM5.prototype.code_fence_start = "";
litert.lm.proto.MiniCPM5.prototype.code_fence_end = "";
litert.lm.proto.MiniCPM5.prototype.escape_fence_strings = false;
litert.lm.proto.MiniCPM5.prototype.tool_code_regex = "";

litert.lm.proto.MiniCpmV4 = class MiniCpmV4 {

    static decode(reader, length) {
        const message = new litert.lm.proto.MiniCpmV4();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.Qwen4 = class Qwen4 {

    static decode(reader, length) {
        const message = new litert.lm.proto.Qwen4();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.start_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.end_of_image_token = litert.lm.proto.TokenUnion.decode(reader, reader.uint32());
                    break;
                case 3:
                    message.patch_width = reader.int32();
                    break;
                case 4:
                    message.patch_height = reader.int32();
                    break;
                case 5:
                    message.max_num_patches = reader.int32();
                    break;
                case 6:
                    message.pooling_kernel_size = reader.int32();
                    break;
                case 7:
                    message.temporal_patch_size = reader.int32();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.Qwen4.prototype.start_of_image_token = null;
litert.lm.proto.Qwen4.prototype.end_of_image_token = null;
litert.lm.proto.Qwen4.prototype.patch_width = 0;
litert.lm.proto.Qwen4.prototype.patch_height = 0;
litert.lm.proto.Qwen4.prototype.max_num_patches = 0;
litert.lm.proto.Qwen4.prototype.pooling_kernel_size = 0;
litert.lm.proto.Qwen4.prototype.temporal_patch_size = 0;

litert.lm.proto.TokenUnion = class TokenUnion {

    get token_union() {
        litert.lm.proto.TokenUnion.token_unionSet = litert.lm.proto.TokenUnion.token_unionSet || new Set(["token_ids", "token_str"]);
        return Object.keys(this).find((key) => litert.lm.proto.TokenUnion.token_unionSet.has(key) && this[key] !== null);
    }

    static decode(reader, length) {
        const message = new litert.lm.proto.TokenUnion();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.token_ids = litert.lm.proto.TokenIds.decode(reader, reader.uint32());
                    break;
                case 2:
                    message.token_str = reader.string();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.TokenIds = class TokenIds {

    constructor() {
        this.ids = [];
    }

    static decode(reader, length) {
        const message = new litert.lm.proto.TokenIds();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.ids = reader.array(message.ids, () => reader.int32(), tag);
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.SamplerParameters = class SamplerParameters {

    static decode(reader, length) {
        const message = new litert.lm.proto.SamplerParameters();
        const end = length === undefined ? reader.length : reader.position + length;
        while (reader.position < end) {
            const tag = reader.uint32();
            switch (tag >>> 3) {
                case 1:
                    message.type = reader.int32();
                    break;
                case 2:
                    message.k = reader.int32();
                    break;
                case 3:
                    message.p = reader.float();
                    break;
                case 4:
                    message.temperature = reader.float();
                    break;
                case 5:
                    message.seed = reader.int32();
                    break;
                case 6:
                    message.backend = reader.int32();
                    break;
                case 7:
                    message.compute_exact_log_probs = reader.bool();
                    break;
                default:
                    reader.skipType(tag & 7);
                    break;
            }
        }
        return message;
    }
};

litert.lm.proto.SamplerParameters.prototype.type = 0;
litert.lm.proto.SamplerParameters.prototype.k = 0;
litert.lm.proto.SamplerParameters.prototype.p = 0;
litert.lm.proto.SamplerParameters.prototype.temperature = 0;
litert.lm.proto.SamplerParameters.prototype.seed = 0;
litert.lm.proto.SamplerParameters.prototype.backend = 0;
litert.lm.proto.SamplerParameters.prototype.compute_exact_log_probs = false;

litert.lm.proto.SamplerParameters.Type = {
    "TYPE_UNSPECIFIED": 0,
    "TOP_K": 1,
    "TOP_P": 2,
    "GREEDY": 3
};

litert.lm.proto.SamplerParameters.Backend = {
    "UNSPECIFIED": 0,
    "CPU": 1,
    "GPU": 2
};
