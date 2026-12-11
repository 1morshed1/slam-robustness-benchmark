"""Per-frame TUM trajectory for monocular ORB-SLAM3 (upstream saves keyframes only).

1. System::SaveTrajectoryTUM: drop the MONOCULAR guard, and skip frames whose reference keyframe
   is not in the current (final) map. Their poses live in another map's frame and scale, so they
   are "not written" (lower coverage) rather than placed in the wrong frame.
2. mono_tum: no viewer (headless), and also save CameraTrajectory.txt.
"""
from pathlib import Path

root = Path("/opt/ORB_SLAM3")


def sub(path: Path, old: str, new: str) -> None:
    s = path.read_text()
    assert s.count(old) == 1, f"{path}: expected one match for {old!r}"
    path.write_text(s.replace(old, new))


system = root / "src/System.cc"
sub(system,
    '    if(mSensor==MONOCULAR)\n    {\n        cerr << "ERROR: SaveTrajectoryTUM cannot be used for monocular." << endl;\n        return;\n    }\n\n    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();\n    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);\n',
    '    vector<KeyFrame*> vpKFs = mpAtlas->GetAllKeyFrames();\n    sort(vpKFs.begin(),vpKFs.end(),KeyFrame::lId);\n    Map* pCurrentMap = vpKFs[0]->GetMap();\n')
sub(system,
    '        Trw = Trw * pKF->GetPose() * Two;\n\n        Sophus::SE3f Tcw = (*lit) * Trw;',
    '        if(pKF->GetMap() != pCurrentMap)\n            continue;\n\n        Trw = Trw * pKF->GetPose() * Two;\n\n        Sophus::SE3f Tcw = (*lit) * Trw;')

mono = root / "Examples/Monocular/mono_tum.cc"
sub(mono, "ORB_SLAM3::System::MONOCULAR,true)", "ORB_SLAM3::System::MONOCULAR,false)")
sub(mono, '    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");',
    '    SLAM.SaveTrajectoryTUM("CameraTrajectory.txt");\n'
    '    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");')
print("patched")
