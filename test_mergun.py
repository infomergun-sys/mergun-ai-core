import os
from mergun_core import mergun_respond, mergun_build_code

if not os.getenv("OPENAI_API_KEY"):
    print("АНХААР: OPENAI_API_KEY тохируулаагүй байна. Жишээ нь:")
    print('$env:OPENAI_API_KEY="sk-..."')
    raise SystemExit(1)

print("=== 1. МЭРГҮНИЙ ХАРИУЛТ + САНАХ ОЙ ===")
reply = mergun_respond(
    user_id="zaya_dev",
    message="Мэргүн системийн гол зорилго ба өөрийгөө хөгжүүлэх 2 үндсэн зарчмыг товч бич."
)
print(reply)

print("\n=== 2. МЭРГҮН ӨӨРӨӨ КОД БИЧИЖ ШАЛГАХ ===")
code_result = mergun_build_code(
    task="Тоон массивын дундаж болон өсөлт/бууралтын хувийг тооцоолох Python функц бич",
    target_file="metrics_helper.py",
)
print("Файл:", code_result["file"])
print("Шалгалт амжилттай юу:", code_result["passed"])
print("Оролдлогын тоо:", code_result["attempts"])
print("Тайлан:", code_result["summary"])
print("Лог:", code_result["log"])
