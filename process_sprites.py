from PIL import Image
import numpy as np
import os

asset_dir = os.path.join(os.path.dirname(__file__), "assets")

def remove_checkerboard(img, tolerance=25):
    """Detect checkerboard pattern (light gray + white squares) and make transparent."""
    if img.mode != 'RGB':
        img = img.convert('RGB')
    arr = np.array(img)
    h, w = arr.shape[:2]
    
    # Sample corner pixels to identify checkerboard colors
    # Checkerboard is typically ~200,200,200 and ~255,255,255
    corners = [
        arr[2, 2], arr[2, w-3], arr[h-3, 2], arr[h-3, w-3],
        arr[5, 5], arr[5, 10], arr[10, 5], arr[10, 10]
    ]
    
    # Find the two most common light colors in corners
    light_pixels = [c for c in corners if c.mean() > 180]
    if not light_pixels:
        print("  No light checkerboard detected, returning as-is")
        return img.convert('RGBA')
    
    # Checkerboard colors
    cb_dark = np.array([200, 200, 200])   # light gray squares
    cb_light = np.array([255, 255, 255])  # white squares
    
    # Calculate distance to both checkerboard colors
    dist_dark = np.sqrt(np.sum((arr.astype(float) - cb_dark)**2, axis=2))
    dist_light = np.sqrt(np.sum((arr.astype(float) - cb_light)**2, axis=2))
    
    # Pixel is background if close to either checkerboard color
    bg_mask = (dist_dark < tolerance) | (dist_light < tolerance)
    
    # Also catch near-white and near-gray pixels
    gray_mask = (np.abs(arr[:,:,0].astype(float) - arr[:,:,1].astype(float)) < 10) & \
                (np.abs(arr[:,:,1].astype(float) - arr[:,:,2].astype(float)) < 10) & \
                (arr[:,:,0].astype(float) > 180)
    bg_mask = bg_mask | gray_mask
    
    # Create RGBA
    rgba = np.dstack([arr, np.where(bg_mask, 0, 255).astype(np.uint8)])
    
    # Clean up: remove semi-transparent edges (feathering)
    alpha = rgba[:,:,3]
    alpha[alpha < 128] = 0
    alpha[alpha >= 128] = 255
    rgba[:,:,3] = alpha
    
    result = Image.fromarray(rgba, 'RGBA')
    
    # Report how much was removed
    bg_pct = (bg_mask.sum() / (h * w)) * 100
    print(f"  Removed {bg_pct:.1f}% checkerboard background")
    return result


# Process sprite sheet frames
print("=== Processing character frames ===")
sheet = Image.open(os.path.join(asset_dir, "cookie_character.png"))
if sheet.mode != 'RGB':
    sheet = sheet.convert('RGB')
w, h = sheet.size
frame_w = w // 4

for i in range(4):
    left = i * frame_w
    crop = sheet.crop((left, 0, left + frame_w, h))
    print(f"Frame {i}:")
    cleaned = remove_checkerboard(crop, tolerance=22)
    # Trim transparent borders
    bbox = cleaned.getbbox()
    if bbox:
        cleaned = cleaned.crop(bbox)
    cleaned.save(os.path.join(asset_dir, f"cookie_run_{i}.png"))
    print(f"  Final size: {cleaned.size}")

# Process obstacle, jelly, coin
print("\n=== Processing obstacles & collectibles ===")
for name in ["obstacle.png", "jelly.png", "coin.png"]:
    img = Image.open(os.path.join(asset_dir, name))
    print(f"{name} ({img.size}):")
    cleaned = remove_checkerboard(img, tolerance=22)
    bbox = cleaned.getbbox()
    if bbox:
        cleaned = cleaned.crop(bbox)
    cleaned.save(os.path.join(asset_dir, name))
    print(f"  Final size: {cleaned.size}")

# Background and ground - just convert, keep as-is (they're full scenes)
print("\n=== Processing background & ground ===")
for name in ["background.png", "ground.png"]:
    img = Image.open(os.path.join(asset_dir, name))
    if img.mode != 'RGBA':
        img = img.convert('RGBA')
    img.save(os.path.join(asset_dir, name))
    print(f"  {name}: {img.size}, mode={img.mode}")

print("\n=== All processing complete ===")
for f in sorted(os.listdir(asset_dir)):
    fpath = os.path.join(asset_dir, f)
    sz = os.path.getsize(fpath)
    print(f"  {f}: {sz//1024}KB")
