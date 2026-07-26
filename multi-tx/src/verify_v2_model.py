import torch
from models import TemporalDETRHEALPix_v2

def test_v2_model():
    print("Initializing TemporalDETRHEALPix_v2...")
    model = TemporalDETRHEALPix_v2(
        nside=8, 
        time_bins=20, 
        hidden_dim=256,
        num_encoder_layers=2,
        num_queries=2
    )
    print("Model initialized successfully.")
    
    # Create dummy input [Batch, Time, Npix]
    # nside=8 -> npix=768
    batch_size = 2
    time_bins = 20
    npix = 12 * 8 * 8
    
    x = torch.randn(batch_size, time_bins, npix)
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    print("Running forward pass...")
    try:
        output = model(x)
        print(f"Output shape: {output.shape}")
        
        # Expected: [Batch, Num_Queries * Values] = [2, 2 * 3] = [2, 6]
        expected_shape = (batch_size, 6)
        
        if output.shape == expected_shape:
            print("✅ VERIFICATION SUCCESS: Output shape matches expected shape.")
        else:
            print(f"❌ VERIFICATION FAILED: Expected {expected_shape}, got {output.shape}")
            
    except Exception as e:
        print(f"❌ VERIFICATION FAILED with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_v2_model()
