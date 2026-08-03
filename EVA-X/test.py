from eva_x import eva_x_small_patch16

model = eva_x_small_patch16(pretrained="checkpoints/eva_x_small_patch16_merged520k_mim.pt"
)

print(model)
print("Model loaded successfully!")