import numpy as np
import os
from glob import glob

# Import functions from main script
from task3_baum_welch_training import (
    load_mfcc_file,
    extract_word_label,
    log_gaussian_pdf,
    forward_algorithm,
    backward_algorithm,
    compute_gamma,
    compute_xi,
    logsumexp
)

def test_file_loading():
    """Test MFCC file loading"""
    print("\n" + "="*60)
    print("TEST 1: MFCC File Loading")
    print("="*60)
    
    # Find first MFCC file
    mfcc_files = glob("mfcc-coeffs-development/*_mfcc.csv")
    
    if not mfcc_files:
        print("❌ FAILED: No MFCC files found!")
        print("   Make sure 'mfcc-coeffs-development/' folder exists")
        return False
    
    test_file = mfcc_files[0]
    print(f"Loading test file: {test_file}")
    
    try:
        obs = load_mfcc_file(test_file)
        print(f"✅ PASSED: Loaded shape {obs.shape}")
        
        # Verify shape
        if obs.shape[0] != 13:
            print(f"❌ WARNING: Expected 13 MFCC dims, got {obs.shape[0]}")
            return False
        
        print(f"   MFCC dimensions: {obs.shape[0]}")
        print(f"   Time frames: {obs.shape[1]}")
        print(f"   Value range: [{np.min(obs):.2f}, {np.max(obs):.2f}]")
        
        return True
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False


def test_word_extraction():
    """Test word label extraction"""
    print("\n" + "="*60)
    print("TEST 2: Word Label Extraction")
    print("="*60)
    
    test_cases = [
        ("sp01a_w01_heed_mfcc.csv", 1),
        ("sp01a_w02_hid_mfcc.csv", 2),
        ("sp01a_w11_heard_mfcc.csv", 11),
    ]
    
    all_passed = True
    for filename, expected in test_cases:
        result = extract_word_label(filename)
        if result == expected:
            print(f"✅ PASSED: {filename} → {result}")
        else:
            print(f"❌ FAILED: {filename} → {result} (expected {expected})")
            all_passed = False
    
    return all_passed


def test_initialization_loading():
    """Test loading Task 2 initialization"""
    print("\n" + "="*60)
    print("TEST 3: Initialization Loading")
    print("="*60)
    
    init_files = [
        "hmm_init_task2.npz",
        "hmm_init_task2_kmeans.npz"
    ]
    
    loaded = False
    for init_file in init_files:
        if os.path.exists(init_file):
            print(f"Found: {init_file}")
            try:
                data = np.load(init_file, allow_pickle=True)
                print(f"✅ PASSED: Loaded {init_file}")
                print(f"   Files in archive: {list(data.files)[:5]}...")
                
                # Check required fields
                required = ['init_A', 'global_mean', 'global_var', 'variance_floor']
                for field in required:
                    if field in data:
                        print(f"   ✅ {field}: shape {data[field].shape}")
                    else:
                        print(f"   ❌ Missing: {field}")
                
                loaded = True
                break
                
            except Exception as e:
                print(f"❌ FAILED: {e}")
    
    if not loaded:
        print("❌ FAILED: No initialization file found!")
        print("   Expected: hmm_init_task2.npz or hmm_init_task2_kmeans.npz")
        return False
    
    return True


def test_log_gaussian():
    """Test log Gaussian PDF computation"""
    print("\n" + "="*60)
    print("TEST 4: Log Gaussian PDF")
    print("="*60)
    
    # Simple test case
    x = np.array([1.0, 2.0, 3.0])
    mu = np.array([1.0, 2.0, 3.0])
    var = np.array([1.0, 1.0, 1.0])
    
    log_prob = log_gaussian_pdf(x, mu, var)
    
    # At mean, Gaussian is maximized
    # For 3D Gaussian with unit variance: log N(μ|μ,I) = -1.5*log(2π)
    expected = -1.5 * np.log(2 * np.pi)
    
    print(f"Test: x = μ (should give maximum probability)")
    print(f"Result: {log_prob:.4f}")
    print(f"Expected: {expected:.4f}")
    
    if np.abs(log_prob - expected) < 0.01:
        print("✅ PASSED: Log Gaussian PDF correct")
        return True
    else:
        print("❌ FAILED: Log Gaussian PDF incorrect")
        return False


def test_forward_backward():
    """Test forward-backward algorithms"""
    print("\n" + "="*60)
    print("TEST 5: Forward-Backward Algorithms")
    print("="*60)
    
    # Load sample observation
    mfcc_files = glob("mfcc-coeffs-development/*_mfcc.csv")
    if not mfcc_files:
        print("❌ FAILED: No MFCC files found")
        return False
    
    obs = load_mfcc_file(mfcc_files[0])
    
    # Load initialization
    init_files = ["hmm_init_task2.npz", "hmm_init_task2_kmeans.npz"]
    init_data = None
    for f in init_files:
        if os.path.exists(f):
            init_data = np.load(f)
            break
    
    if init_data is None:
        print("❌ FAILED: No initialization file found")
        return False
    
    # Setup simple model
    A = init_data['init_A']
    means = np.tile(init_data['global_mean'], (8, 1))
    covs = np.tile(init_data['global_var'], (8, 1))
    
    print(f"Testing with observation shape: {obs.shape}")
    print(f"Model: {A.shape[0]} states, {means.shape[1]} dims")
    
    try:
        # Test forward
        print("\nTesting Forward Algorithm...")
        log_alpha, log_likelihood = forward_algorithm(obs, A, means, covs)
        
        print(f"✅ Forward completed")
        print(f"   log_alpha shape: {log_alpha.shape}")
        print(f"   log_likelihood: {log_likelihood:.4f}")
        print(f"   No NaN: {not np.any(np.isnan(log_alpha))}")
        print(f"   No Inf: {not np.any(np.isinf(log_alpha))}")
        
        if np.any(np.isnan(log_alpha)) or np.any(np.isinf(log_alpha)):
            print("❌ FAILED: Forward algorithm produced NaN or Inf")
            return False
        
        # Test backward
        print("\nTesting Backward Algorithm...")
        log_beta = backward_algorithm(obs, A, means, covs)
        
        print(f"✅ Backward completed")
        print(f"   log_beta shape: {log_beta.shape}")
        print(f"   No NaN: {not np.any(np.isnan(log_beta))}")
        print(f"   No Inf: {not np.any(np.isinf(log_beta))}")
        
        if np.any(np.isnan(log_beta)) or np.any(np.isinf(log_beta)):
            print("❌ FAILED: Backward algorithm produced NaN or Inf")
            return False
        
        # Test gamma
        print("\nTesting Gamma Computation...")
        gamma = compute_gamma(log_alpha, log_beta)
        
        print(f"✅ Gamma completed")
        print(f"   gamma shape: {gamma.shape}")
        print(f"   gamma range: [{np.min(gamma):.4f}, {np.max(gamma):.4f}]")
        
        # Check normalization
        row_sums = np.sum(gamma, axis=1)
        normalized = np.allclose(row_sums, 1.0, atol=1e-6)
        print(f"   Rows sum to 1: {normalized}")
        
        if not normalized:
            print("❌ FAILED: Gamma rows don't sum to 1")
            return False
        
        # Test xi
        print("\nTesting Xi Computation...")
        xi = compute_xi(obs, A, means, covs, log_alpha, log_beta)
        
        print(f"✅ Xi completed")
        print(f"   xi shape: {xi.shape}")
        print(f"   xi range: [{np.min(xi):.4f}, {np.max(xi):.4f}]")
        
        print("\n✅ PASSED: All forward-backward tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_logsumexp():
    """Test log-sum-exp implementation"""
    print("\n" + "="*60)
    print("TEST 6: Log-Sum-Exp")
    print("="*60)
    
    # Test case: log(exp(-1000) + exp(-1001) + exp(-1002))
    # Should handle underflow gracefully
    log_values = np.array([-1000, -1001, -1002])
    result = logsumexp(log_values)
    
    print(f"Test values: {log_values}")
    print(f"Result: {result:.4f}")
    print(f"No overflow: {not np.isinf(result)}")
    
    if np.isinf(result) or np.isnan(result):
        print("❌ FAILED: Log-sum-exp overflow")
        return False
    
    # Test case 2: Standard values
    log_values2 = np.array([0.0, -1.0, -2.0])
    result2 = logsumexp(log_values2)
    expected2 = np.log(np.exp(0.0) + np.exp(-1.0) + np.exp(-2.0))
    
    print(f"\nTest values: {log_values2}")
    print(f"Result: {result2:.4f}")
    print(f"Expected: {expected2:.4f}")
    
    if np.abs(result2 - expected2) < 1e-6:
        print("✅ PASSED: Log-sum-exp correct")
        return True
    else:
        print("❌ FAILED: Log-sum-exp incorrect")
        return False


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*60)
    print("TASK 3 IMPLEMENTATION TEST SUITE")
    print("="*60)
    
    tests = [
        ("File Loading", test_file_loading),
        ("Word Extraction", test_word_extraction),
        ("Initialization Loading", test_initialization_loading),
        ("Log Gaussian PDF", test_log_gaussian),
        ("Log-Sum-Exp", test_logsumexp),
        ("Forward-Backward", test_forward_backward),
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n❌ {name} CRASHED: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{status}: {name}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Ready to run full training.")
        print("\nNext step: python task3_baum_welch_training.py")
    else:
        print("\n⚠️  Some tests failed. Fix issues before running full training.")
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)