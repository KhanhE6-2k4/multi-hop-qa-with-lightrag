"""
Hệ thống cache model lên Hugging Face Hub
Giúp lưu và load model nhanh hơn giữa các session Colab
"""

import os
from huggingface_hub import HfApi, login, hf_hub_download, snapshot_download
from pathlib import Path
import shutil

class HFModelCache:
    def __init__(self, hf_token, cache_repo_name="model-cache"):
        """
        Args:
            hf_token: Hugging Face token
            cache_repo_name: Tên repo để lưu cache (VD: "username/model-cache")
        """
        self.hf_token = hf_token
        self.cache_repo_name = cache_repo_name
        self.api = HfApi()
        login(token=hf_token)
        
        # Tạo repo nếu chưa có
        try:
            self.api.create_repo(cache_repo_name, repo_type="model", exist_ok=True)
            print(f"Repo '{cache_repo_name}' ready!")
        except Exception as e:
            print(f"Repo exists or created: {e}")
    
    def save_model_cache(self, model_name, local_cache_dir=None):
        """
        Lưu cache của model đã download lên HF Hub
        
        Args:
            model_name: Tên model (VD: "bert-base-uncased")
            local_cache_dir: Thư mục cache local (mặc định: ~/.cache/huggingface)
        """
        if local_cache_dir is None:
            local_cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        
        # Tìm thư mục cache của model
        cache_dirs = list(Path(local_cache_dir).glob(f"models--{model_name.replace('/', '--')}*"))
        
        if not cache_dirs:
            print(f"Không tìm thấy cache cho model: {model_name}")
            return False
        
        cache_dir = cache_dirs[0]
        print(f"Đang upload cache từ: {cache_dir}")
        
        # Upload lên HF Hub
        try:
            self.api.upload_folder(
                folder_path=str(cache_dir),
                path_in_repo=f"cache/{model_name.replace('/', '--')}",
                repo_id=self.cache_repo_name,
                repo_type="model"
            )
            print(f"Đã lưu cache của '{model_name}' lên Hub!")
            return True
        except Exception as e:
            print(f"Lỗi upload: {e}")
            return False
    
    def load_model_cache(self, model_name, local_cache_dir=None):
        """
        Download cache của model từ HF Hub về local
        
        Args:
            model_name: Tên model
            local_cache_dir: Thư mục cache local
        """
        if local_cache_dir is None:
            local_cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        
        local_cache_dir = Path(local_cache_dir)
        local_cache_dir.mkdir(parents=True, exist_ok=True)
        
        cache_path = f"cache/{model_name.replace('/', '--')}"
        
        try:
            print(f"Đang download cache cho '{model_name}'...")
            
            # Download toàn bộ cache folder
            downloaded_path = snapshot_download(
                repo_id=self.cache_repo_name,
                repo_type="model",
                allow_patterns=f"{cache_path}/**",
                local_dir=str(local_cache_dir.parent),
                local_dir_use_symlinks=False
            )
            
            print(f"Đã load cache về: {downloaded_path}")
            return True
        except Exception as e:
            print(f"Không tìm thấy cache hoặc lỗi: {e}")
            return False
    
    def list_cached_models(self):
        """Liệt kê các model đã cache trên Hub"""
        try:
            files = self.api.list_repo_files(self.cache_repo_name, repo_type="model")
            cached_models = set()
            for f in files:
                if f.startswith("cache/"):
                    model = f.split("/")[1].replace("models--", "").replace("--", "/")
                    cached_models.add(model)
            
            print(f"Các model đã cache ({len(cached_models)}):")
            for model in sorted(cached_models):
                print(f"  - {model}")
            return list(cached_models)
        except Exception as e:
            print(f"Lỗi: {e}")
            return []