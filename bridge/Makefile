CC = clang
CFLAGS = -O2 -fobjc-arc -fmodules
LDFLAGS = -framework Foundation -framework IOSurface -dynamiclib

TARGET = libane_bridge.dylib

all: $(TARGET)

$(TARGET): ane_bridge.m
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -f $(TARGET)

.PHONY: all clean
