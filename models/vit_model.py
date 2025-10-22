import torch
from torch import nn
import torch.nn.functional as F

IMAGE_SIZE = 256               # matching your dataset preprocessing
PATCH_SIZE = 16
IN_CHANNELS = 3
EMBED_DIM = 768                # ViT-base style
NUM_LAYERS = 8                 # reduced depth for brain tumor task
NUM_HEADS = 8                  # attention heads (should divide EMBED_DIM)
MLP_DIM = EMBED_DIM * 4
NUM_CLASSES = 2                # binary classification: tumor/no-tumor
BATCH_SIZE = 16                # matching your batch size
NUM_EPOCHS = 100
LR = 1e-4
WEIGHT_DECAY = 0.01            # weight decay for AdamW
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
PRINT_EVERY_BATCH = 50


class PatchEmbedding(nn.Module):
    """
    Converts image into sequence of patches and embeds them.
    Uses Conv2d with kernel_size = patch_size, stride = patch_size
    """
    def __init__(self, img_size=IMAGE_SIZE, patch_size=PATCH_SIZE, in_chans=IN_CHANNELS, embed_dim=EMBED_DIM):
        super().__init__()
        assert img_size % patch_size == 0, f"Image size {img_size} must be divisible by patch size {patch_size}"
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # Convolution that acts as patch embedding
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        assert H == self.img_size and W == self.img_size, \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size}*{self.img_size})"

        x = self.proj(x)                    # (B, embed_dim, H//patch_size, W//patch_size)
        x = x.flatten(2)                    # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)               # (B, num_patches, embed_dim)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self Attention mechanism"""
    def __init__(self, embed_dim=EMBED_DIM, num_heads=NUM_HEADS, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Linear projections for Q, K, V
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, C = x.shape

        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (B, num_heads, N, head_dim)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)

        return x


class MLP(nn.Module):
    """Feed-forward network"""
    def __init__(self, in_features, hidden_features, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class TransformerEncoderBlock(nn.Module):
    """Single Transformer encoder block with self-attention and MLP"""
    def __init__(self, embed_dim=EMBED_DIM, num_heads=NUM_HEADS, mlp_ratio=4.0, dropout=0.1, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.drop_path = nn.Identity()  # Can implement DropPath for regularization
        self.norm2 = nn.LayerNorm(embed_dim)

        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = MLP(embed_dim, hidden_dim, dropout)

    def forward(self, x):
        # Pre-norm architecture (norm before attention/MLP)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class BrainTumorViT(nn.Module):
    """Vision Transformer for Brain Tumor Binary Classification"""
    def __init__(self, img_size=IMAGE_SIZE, patch_size=PATCH_SIZE, in_chans=IN_CHANNELS,
                 embed_dim=EMBED_DIM, depth=NUM_LAYERS, num_heads=NUM_HEADS, mlp_ratio=4.0,
                 num_classes=NUM_CLASSES, dropout=0.1, drop_path_rate=0.0):
        super().__init__()

        self.num_classes = num_classes
        self.embed_dim = embed_dim

        # Patch embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        # CLS token - learnable classification token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional embedding - learnable position encoding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)

        # Stochastic depth (drop path) rates
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        # Transformer encoder blocks
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                drop_path=dpr[i]
            )
            for i in range(depth)
        ])

        # Final layer norm
        self.norm = nn.LayerNorm(embed_dim)

        # Classification head
        self.head = nn.Linear(embed_dim, num_classes)

        # Initialize weights
        self.init_weights()

    def init_weights(self):
        """Initialize model weights"""
        # Initialize positional embedding
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # Initialize CLS token
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        # Initialize classification head
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        B = x.shape[0]

        # Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)

        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches + 1, embed_dim)

        # Add positional embedding
        x = x + self.pos_embed
        x = self.pos_dropout(x)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final layer norm
        x = self.norm(x)

        # Classification: use CLS token
        cls_output = x[:, 0]  # (B, embed_dim)
        logits = self.head(cls_output)  # (B, num_classes)

        return logits