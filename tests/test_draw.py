from hook_status_agent.perception.draw import yolo_line_to_det


def test_yolo_line_roundtrip():
    det = yolo_line_to_det("2 0.5 0.5 0.2 0.4", 1000, 800)
    assert det is not None
    assert det.class_name == "Belt_Hooked"
    x1, y1, x2, y2 = det.xyxy
    assert abs(x1 - 400) < 1e-6
    assert abs(y1 - 240) < 1e-6
    assert abs(x2 - 600) < 1e-6
    assert abs(y2 - 560) < 1e-6
