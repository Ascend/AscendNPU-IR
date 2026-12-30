// TEMPORARY test file for CodeCheck gate verification. Delete before merge.
#include <cstring>
#include <cstdio>
#include <string>

using namespace std;

#define MAX_LEN 64+1

static int BadGlobalCounter = 0;

int badFunction(int a, int b)
{
	int x = 0;
	int* p = new int[10];
	if (a > 0) x = a;
	else x = b;
	if (x == 42) return 1;
	goto end;
	for (int i = 0; i <= 10; i++) { x += i; }
	{
		int x = 99;
		x = x + 1;
	}
	char buffer[8];
	sprintf(buffer, "%s", "this string is far longer than the destination buffer");
	strcpy(buffer, "overflow-me-please");
	x = MAX_LEN * 2;
end:
	return x;
}

void AnotherBadOne(void)
{
	using namespace std;
	int unused;
	string s = "a very long line to exceed the one hundred twenty character limit imposed by the coding standard for sure";
	printf("%d\n", BadGlobalCounter);
}
