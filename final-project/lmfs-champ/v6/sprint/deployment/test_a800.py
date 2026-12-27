"""Synthetic CPU tests. No driver loads, device enumeration, sockets or processes."""
import ctypes
from dataclasses import replace
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import uuid

import a800_policy as p
import launch_a800

UID = "GPU-11111111-2222-3333-4444-555555555555"
NAME = "NVIDIA A800-SXM4-80GB"
GRANT = p.Grant(UID, p.MIN_BYTES, "synthetic-test-only", True)
BASE = ["--max-model-len", "8192", "--gpu-memory-utilization", "0.80"]
MASK = {"CUDA_VISIBLE_DEVICES": UID}
ARGS = dict(uuid=UID, quota_bytes=p.MIN_BYTES, peak=4, confirm_shared=True)
CARD = p.Identity(UID, UID, NAME, NAME, "00000000:AC:00.0", "0000:ac:00.0",
                  80*p.GIB, 80*p.GIB, 20*p.GIB)


class Policy(unittest.TestCase):
    def test_unassigned_before_io(self):
        self.assertIsNone(p.ASSIGNMENT)
        with patch.object(p, "_probe") as probe, patch.object(launch_a800.subprocess,"Popen") as process:
            with patch.object(sys,"argv",["launch_a800.py","--uuid",UID,"--quota-bytes",
                                        str(p.MIN_BYTES),"--confirm-shared"]):
                with self.assertRaisesRegex(RuntimeError,"No packaged"):
                    launch_a800.main()
            probe.assert_not_called()
            process.assert_not_called()

    def test_unauthorized_never_probe(self):
        cases = [(replace(GRANT, shared=False),ARGS,MASK),
                 (replace(GRANT, reference=""),ARGS,MASK)]
        for change in [dict(confirm_shared=False),dict(uuid="0"),dict(quota_bytes=20*p.GIB),
                       dict(peak=1),dict(peak=5)]:
            cases.append((GRANT,dict(ARGS,**change),MASK))
        for env in [{},dict(CUDA_VISIBLE_DEVICES="0"),dict(CUDA_VISIBLE_DEVICES=UID+",1"),
                    dict(MASK,NVIDIA_VISIBLE_DEVICES="all"),dict(MASK,LMFS_L40_SLOT="0"),
                    dict(MASK,LMFS_SHARED="0"),dict(MASK,LMFS_MAX_ACTIVE="8")]:
            cases.append((GRANT,ARGS,env))
        with patch.object(p,"_probe") as probe:
            for grant,args,env in cases:
                with patch.object(p,"ASSIGNMENT",grant), self.assertRaises(RuntimeError):
                    p.prepare(NS(**args),env,BASE)
            probe.assert_not_called()

    @patch.object(p,"ASSIGNMENT",GRANT)
    def test_failed_identity_and_capacity(self):
        for change in [dict(nv_uuid="GPU-other"),dict(cuda_uuid="MIG-123"),dict(cuda_pci="0000:ac:01.0"),
                       dict(nv_name="NVIDIA L40"),dict(cuda_name="NVIDIA GeForce RTX 5090"),
                       dict(nv_pci=""),dict(cuda_total=p.MIN_BYTES-1),
                       dict(nv_total=79*p.GIB),dict(nv_free=18*p.GIB-1)]:
            with patch.object(p,"_probe",return_value=replace(CARD,**change)), self.assertRaises(RuntimeError):
                p.prepare(NS(**ARGS),MASK,BASE)

    def test_busy_shared_decimal_binary_and_fractional_mib(self):
        for quota in (20_000_000_000,20*p.GIB):
            for total in (quota, 40*p.GIB+17, 80*p.GIB):
                for peak in (2,3,4):
                    args=NS(**dict(ARGS,quota_bytes=quota,peak=peak))
                    with patch.object(p,"ASSIGNMENT",replace(GRANT,quota_bytes=quota)), \
                         patch.object(p,"_probe",return_value=replace(CARD,cuda_total=total)):
                        cmd, profile=p.prepare(args,MASK,BASE)
                    self.assertEqual(profile["total_mib"],(total+p.MIB-1)//p.MIB)
                    self.assertEqual(profile["nominal_budget_mib"],16384)
                    fraction=float(cmd[cmd.index("--gpu-memory-utilization")+1])
                    self.assertLessEqual(fraction*total,16*p.GIB)
                    self.assertGreaterEqual(quota-fraction*total,2*p.GIB)
                    self.assertEqual(cmd[cmd.index("--max-num-seqs")+1],str(peak))
                    self.assertEqual(cmd[cmd.index("--max-num-batched-tokens")+1],"4096")
                    self.assertEqual(p.settings(args)["LMFS_MAX_ACTIVE"],str(peak))

    def test_nvml_mig_multicard_and_errors(self):
        nv=Mock()
        nv.nvmlDeviceGetCount.return_value=1
        nv.nvmlDeviceGetUUID.return_value=UID.encode()
        nv.nvmlDeviceGetName.return_value=NAME
        nv.nvmlDeviceGetPciInfo.return_value=NS(busId=CARD.nv_pci)
        nv.nvmlDeviceGetMemoryInfo.return_value=NS(total=CARD.nv_total,free=CARD.nv_free)
        nv.nvmlDeviceGetMigMode.return_value=(0,0)
        nv.nvmlDeviceIsMigDeviceHandle.return_value=False
        with patch.dict(sys.modules,pynvml=nv), patch.object(p,"_cuda") as cu:
            for method,value in [(nv.nvmlDeviceGetCount,2),(nv.nvmlDeviceGetMigMode,(1,0)),
                                 (nv.nvmlDeviceGetMigMode,(0,1)),(nv.nvmlDeviceIsMigDeviceHandle,True),
                                 (nv.nvmlDeviceGetUUID,"unassigned")]:
                old=method.return_value
                method.return_value=value
                with self.assertRaises(RuntimeError):
                    p._probe(UID)
                method.return_value=old
            nv.nvmlDeviceGetMigMode.side_effect=PermissionError
            with self.assertRaises(PermissionError):
                p._probe(UID)
            nv.nvmlDeviceGetMigMode.side_effect=None
            cu.assert_not_called()
            cu.return_value=(UID, NAME, CARD.cuda_pci, CARD.cuda_total)
            self.assertEqual(p._probe(UID),CARD)
            self.assertEqual(nv.nvmlShutdown.call_count,7)

    def test_mock_driver(self):
        class Fake:
            count=1
            def cuInit(self,flags):return 0
            def cuDeviceGetCount(self,out):
                out._obj.value=self.count
                return 0
            def cuDeviceGet(self,out,index):
                out._obj.value=index
                return 0
            def cuDeviceGetUuid_v2(self,out,dev):
                out.raw=uuid.UUID(UID[4:]).bytes
                return 0
            def cuDeviceGetPCIBusId(self,out,size,dev):
                out.value=CARD.cuda_pci.encode()
                return 0
            def cuDeviceGetName(self,out,size,dev):
                out.value=NAME.encode()
                return 0
            def cuDeviceTotalMem_v2(self,out,dev):
                out._obj.value=CARD.cuda_total
                return 0
        fake=Fake()
        with patch.object(ctypes,"CDLL",return_value=fake):
            self.assertEqual(p._cuda(),(UID,NAME,CARD.cuda_pci,CARD.cuda_total))
            fake.count=2
            with self.assertRaisesRegex(RuntimeError,"CUDA must"):
                p._cuda()
            fake.cuInit=lambda flags:999
            with self.assertRaisesRegex(RuntimeError,"cuInit failed"):
                p._cuda()
