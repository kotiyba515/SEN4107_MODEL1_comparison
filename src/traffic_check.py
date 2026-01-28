from torchvision import datasets

train = datasets.GTSRB(root="data_gtsrb", split="train", download=True)
test  = datasets.GTSRB(root="data_gtsrb", split="test", download=True)

print("Train size:", len(train))
print("Test size:", len(test))
print("Example label:", train[0][1])
