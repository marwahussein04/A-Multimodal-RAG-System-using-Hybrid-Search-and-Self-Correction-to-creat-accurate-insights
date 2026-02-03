"""
Advanced Caching System for Fast PDF Processing
نظام تخزين متقدم للمعالجة السريعة - النسخة المصلحة بالكامل
"""

import os
import json
import hashlib
import pickle
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


class ProcessingCache:
    """نظام تخزين ذكي للملفات المعالجة"""
    
    def __init__(self, cache_dir: str = "cache"):
        """
        Initialize cache system
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # مجلدات فرعية
        self.pdf_cache = self.cache_dir / "pdfs"
        self.equation_cache = self.cache_dir / "equations"
        self.table_cache = self.cache_dir / "tables"
        self.metadata_cache = self.cache_dir / "metadata"
        
        for folder in [self.pdf_cache, self.equation_cache, self.table_cache, self.metadata_cache]:
            folder.mkdir(parents=True, exist_ok=True)
    
    def get_file_hash(self, file_path: str) -> str:
        """حساب hash للملف للتعرف عليه"""
        hasher = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b''):
                hasher.update(chunk)
        return hasher.hexdigest()
    
    def is_cached(self, file_path: str) -> bool:
        """تحقق هل الملف موجود في الـ cache"""
        file_hash = self.get_file_hash(file_path)
        cache_file = self.metadata_cache / f"{file_hash}.json"
        return cache_file.exists()
    
    def save_to_cache(self, file_path: str, data: Dict[str, Any]) -> str:
        """حفظ نتائج المعالجة مع ترميز UTF-8"""
        file_hash = self.get_file_hash(file_path)
        
        metadata = {
            'file_hash': file_hash,
            'filename': Path(file_path).name,
            'processed_at': datetime.now().isoformat(),
            'num_pages': data.get('metadata', {}).get('num_pages', 0),
            'num_equations': len(data.get('equations', [])),
            'num_tables': len(data.get('tables', []))
        }
        
        # حفظ metadata بترميز UTF-8
        with open(self.metadata_cache / f"{file_hash}.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        # حفظ المعادلات بترميز UTF-8
        if data.get('equations'):
            with open(self.equation_cache / f"{file_hash}.json", 'w', encoding='utf-8') as f:
                json.dump(data['equations'], f, indent=2, ensure_ascii=False)
        
        # حفظ الجداول بترميز UTF-8
        if data.get('tables'):
            with open(self.table_cache / f"{file_hash}.json", 'w', encoding='utf-8') as f:
                json.dump(data['tables'], f, indent=2, ensure_ascii=False)
        
        # حفظ البيانات الكاملة (Binary)
        with open(self.pdf_cache / f"{file_hash}.pkl", 'wb') as f:
            pickle.dump(data, f)
        
        return file_hash
    
    def load_from_cache(self, file_path: str) -> Optional[Dict[str, Any]]:
        """تحميل البيانات من الـ cache"""
        if not self.is_cached(file_path):
            return None
        
        file_hash = self.get_file_hash(file_path)
        cache_file = self.pdf_cache / f"{file_hash}.pkl"
        
        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            print(f"✅ Loaded from cache: {Path(file_path).name}")
            return data
        except Exception as e:
            print(f"❌ Cache load error: {e}")
            return None
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """حساب إحصائيات الـ cache بدقة وبدون أخطاء"""
        stats = {
            'total_cached_files': len(list(self.metadata_cache.glob('*.json'))),
            'total_equations': 0,
            'total_tables': 0,
            'cache_size_mb': 0
        }
        
        # حساب الحجم الكلي
        for folder in [self.pdf_cache, self.equation_cache, self.table_cache, self.metadata_cache]:
            for file in folder.glob('*'):
                stats['cache_size_mb'] += file.stat().st_size / (1024 * 1024)
        
        stats['cache_size_mb'] = round(stats['cache_size_mb'], 2)
        
        # عد المعادلات المصلح
        for eq_file in self.equation_cache.glob('*.json'):
            try:
                with open(eq_file, 'r', encoding='utf-8') as f:
                    equations = json.load(f)
                    stats['total_equations'] += len(equations)
            except Exception as e:
                print(f"⚠️ Error reading equation cache {eq_file.name}: {e}")
        
        # عد الجداول المصلح
        for table_file in self.table_cache.glob('*.json'):
            try:
                with open(table_file, 'r', encoding='utf-8') as f:
                    tables = json.load(f)
                    stats['total_tables'] += len(tables)
            except Exception as e:
                print(f"⚠️ Error reading table cache {table_file.name}: {e}")
        
        return stats

    def clear_cache(self, file_hash: Optional[str] = None):
        """مسح الـ cache"""
        if file_hash:
            for folder in [self.pdf_cache, self.equation_cache, self.table_cache, self.metadata_cache]:
                for file in folder.glob(f"{file_hash}.*"):
                    file.unlink()
            print(f"✅ Cleared cache for: {file_hash}")
        else:
            for folder in [self.pdf_cache, self.equation_cache, self.table_cache, self.metadata_cache]:
                for file in folder.glob('*'):
                    file.unlink()
            print("✅ Cleared all cache")

# نقطة الانطلاق للتجربة
if __name__ == "__main__":
    cache = ProcessingCache()
    stats = cache.get_cache_stats()
    print("\n📊 Cache Statistics Initialized Successfully!")
    print(f"  - Cached files: {stats['total_cached_files']}")
    print(f"  - Total equations: {stats['total_equations']}")
    print(f"  - Total tables: {stats['total_tables']}")
    print(f"  - Cache size: {stats['cache_size_mb']} MB")