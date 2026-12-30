// TEMPORARY test file: lives under vendored triton dir, must be excluded by CodeCheck.
#include <cstring>

using namespace std;

int BadTritonFunction(int a)
{
	int y = 0;
	char buf[4];
	strcpy(buf, "this-should-be-excluded");
	if (a) return 1;
	goto done;
	y = 7;
done:
	return y;
}
