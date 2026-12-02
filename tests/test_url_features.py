import unittest
from unittest.mock import patch
import numpy as np
from src.url_features import URL_FEATURE_NAMES,URLFeatureTransformer,extract_feature_array,extract_url_features
from src.url_feature_experiments import make_pipelines

class URLFeatureTests(unittest.TestCase):
    def test_empty_and_malformed(self):
        empty=extract_url_features("")
        malformed=extract_url_features("http://[broken")
        self.assertEqual(tuple(empty),URL_FEATURE_NAMES)
        self.assertEqual(empty["url_length"],0.0)
        self.assertEqual(empty["hostname_length"],0.0)
        self.assertEqual(malformed["hostname_length"],0.0)
        self.assertEqual(malformed["is_https"],0.0)
    def test_http_https_and_no_safety_inference(self):
        http=extract_url_features("http://www.example.com/path")
        https=extract_url_features("https://www.example.com/path")
        self.assertEqual(http["is_https"],0.0)
        self.assertEqual(https["is_https"],1.0)
        self.assertEqual(http["subdomain_count_approx"],1.0)
        self.assertEqual(https["host_is_ip_literal"],0.0)
    def test_ip_ports_queries_fragments_userinfo(self):
        f=extract_url_features("https://user:pass@192.0.2.10:8443/a-b?x=1&blank=#frag")
        self.assertEqual(f["hostname_length"],10.0)
        self.assertEqual(f["host_is_ip_literal"],1.0)
        self.assertEqual(f["subdomain_count_approx"],0.0)
        self.assertEqual(f["query_parameter_count"],2.0)
        self.assertEqual(f["has_at_symbol"],1.0)
        self.assertEqual(f["hyphen_count"],1.0)
        self.assertEqual(extract_url_features("https://[2001:db8::1]/")["host_is_ip_literal"],1.0)
    def test_unicode_percent_encoding_and_shortener(self):
        f=extract_url_features("https://t.co/caf%C3%A9?next=%2Flogin")
        self.assertEqual(f["is_known_shortener"],1.0)
        self.assertGreater(f["suspicious_pattern_count"],0)
        self.assertGreater(f["character_entropy"],0)
        self.assertGreater(extract_url_features("https://例え.テスト/道")["hostname_length"],0)
    def test_stable_order_and_types(self):
        x=extract_feature_array(["http://a.example/","https://b.example/login"])
        self.assertEqual(x.shape,(2,len(URL_FEATURE_NAMES)))
        self.assertEqual(x.dtype,np.float32)
        transformer=URLFeatureTransformer().fit(["safe.example"])
        self.assertEqual(tuple(transformer.get_feature_names_out()),URL_FEATURE_NAMES)
    def test_model_input_compatibility_and_train_only_vectorization(self):
        pipelines=make_pipelines()
        train=[f"https://good{i%4}.example/shop/{i}" for i in range(12)]+[f"http://bad{i%4}.example/login/verify/{i}" for i in range(12)]
        y=np.asarray([0]*12+[1]*12,dtype=np.uint8)
        held="https://qzxvholdout.example/qzxvtoken"
        for pipe in pipelines.values():
            pipe.fit(train,y)
            scores=pipe.decision_function([held])
            self.assertEqual(scores.shape,(1,))
            self.assertIn(int(pipe.predict([held])[0]),(0,1))
        char=pipelines["char_tfidf_linear_svm"].named_steps["features"]
        self.assertFalse(any("qzxvtoken" in gram for gram in char.vocabulary_))
    def test_custom_shortener_list_and_no_network(self):
        with patch("socket.getaddrinfo",side_effect=AssertionError("network lookup attempted")), \
             patch("urllib.request.urlopen",side_effect=AssertionError("network request attempted")):
            f=extract_url_features("https://short.example/a",shortener_domains=("short.example",))
        self.assertEqual(f["is_known_shortener"],1.0)

if __name__=="__main__": unittest.main()


