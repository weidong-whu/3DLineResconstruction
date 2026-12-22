#include "sfm_analysis.h"
#include <cstring>
#ifdef _WIN32
#include <io.h>
#endif
#include <sys/stat.h>
#include <stdio.h>


unsigned long byteswap_ulong(unsigned long i)
{
    unsigned int j;
    j = (i << 24);
    j += (i << 8) & 0x00FF0000;
    j += (i >> 8) & 0x0000FF00;
    j += (i >> 24);
    return j;
}

inline int Abs(int x)
{
    return (x ^ (x >> 31)) - (x >> 31);
}

unsigned short byteswap_ushort(unsigned short i)
{
    unsigned short j;
    j = (i << 8);
    j += (i >> 8);
    return j;
}

bool get_image_size_without_decode_image(const char *file_path, int *width, int *height, int *file_size)
{
    bool has_image_size = false;
    *height = -1;
    *width = -1;
    *file_size = -1;
    FILE *fp = fopen(file_path, "rb");
    if (fp == NULL)
        return has_image_size;
    struct stat st;
    char sigBuf[26];
    if (fstat(fileno(fp), &st) < 0)
    {
        fclose(fp);
        return has_image_size;
    }
    else
    {
        *file_size = st.st_size;
    }
    if (fread(&sigBuf, 26, 1, fp) < 1)
    {
        fclose(fp);
        return has_image_size;
    }
    const char *png_signature = "\211PNG\r\n\032\n";
    const char *ihdr_signature = "IHDR";
    const char *gif87_signature = "GIF87a";
    const char *gif89_signature = "GIF89a";
    const char *jpeg_signature = "\377\330";
    const char *bmp_signature = "BM";
    if ((*file_size >= 10) && (memcmp(sigBuf, gif87_signature, strlen(gif87_signature)) == 0 ||
                               memcmp(sigBuf, gif89_signature, strlen(gif89_signature)) == 0))
    {
        // image type: gif
        unsigned short *size_info = (unsigned short *)(sigBuf + 6);
        *width = size_info[0];
        *height = size_info[1];
        has_image_size = true;
    }
    else if ((*file_size >= 24) && (memcmp(sigBuf, png_signature, strlen(png_signature)) == 0 &&
                                    memcmp(sigBuf + 12, ihdr_signature, strlen(ihdr_signature)) == 0))
    {
        // image type:   png
        unsigned long *size_info = (unsigned long *)(sigBuf + 16);
        *width = byteswap_ulong(size_info[0]);
        *height = byteswap_ulong(size_info[1]);
        has_image_size = true;
    }
    else if ((*file_size >= 16) && (memcmp(sigBuf, png_signature, strlen(png_signature)) == 0))
    {
        // image type: old png
        unsigned long *size_info = (unsigned long *)(sigBuf + 8);
        *width = byteswap_ulong(size_info[0]);
        *height = byteswap_ulong(size_info[1]);
        has_image_size = true;
    }
    else if ((*file_size >= 2) && (memcmp(sigBuf, jpeg_signature, strlen(jpeg_signature)) == 0))
    {
        // image type: jpeg
        fseek(fp, 0, SEEK_SET);
        unsigned char b = 0;
        if (fread(&sigBuf, 2, 1, fp) == 1 && fread(&b, 1, 1, fp) == 1)
        {
            int w = -1;
            int h = -1;
            while (b && b != 0xDA)
            {
                while (b != 0xFF)
                {
                    if (fread(&b, 1, 1, fp) != 1) { b = 0; break; }
                }
                if (b != 0xFF) break;
                while (b == 0xFF)
                {
                    if (fread(&b, 1, 1, fp) != 1) { b = 0; break; }
                }
                if (b == 0) break;
                if (b >= 0xC0 && b <= 0xC3)
                {
                    if (fread(&sigBuf, 3, 1, fp) != 1 || fread(&sigBuf, 4, 1, fp) != 1)
                        break;
                    unsigned short *size_info = (unsigned short *)(sigBuf);
                    h = byteswap_ushort(size_info[0]);
                    w = byteswap_ushort(size_info[1]);
                    if (h != -1 && w != -1)
                        break;
                }
                else
                {
                    unsigned short chunk_size = 0;
                    if (fread(&chunk_size, 2, 1, fp) != 1)
                        break;
                    const unsigned short skip = byteswap_ushort(chunk_size);
                    if (skip < 2 || fseek(fp, skip - 2, SEEK_CUR) != 0)
                        break;
                }
                if (fread(&b, 1, 1, fp) != 1)
                    break;
            }
            if (w > 0 && h > 0)
            {
                *width = w;
                *height = h;
                has_image_size = true;
            }
        }
    }
    else if ((*file_size >= 26) && (memcmp(sigBuf, bmp_signature, strlen(bmp_signature)) == 0))
    {
        // image type: bmp
        unsigned int header_size = (*(sigBuf + 14));
        if (header_size == 12)
        {
            unsigned short *size_info = (unsigned short *)(sigBuf + 18);
            *width = size_info[0];
            *height = size_info[1];
        }
        else if (header_size >= 40)
        {
            unsigned int *size_info = (unsigned int *)(sigBuf + 18);
            *width = size_info[0];
            *height = Abs((size_info[1]));
        }
        has_image_size = true;
    }
    else if (*file_size >= 2)
    {
        // image type: ico
        fseek(fp, 0, SEEK_SET);
        unsigned short format = -1;
        unsigned short reserved = -1;
        fread(&reserved, 2, 1, fp);
        fread(&format, 2, 1, fp);
        if (reserved == 0 && format == 1)
        {
            unsigned short num = -1;
            fread(&num, 2, 1, fp);
            if (num > 1)
            {
                printf("this is a muti-ico file.");
            }
            else
            {
                char w = 0, h = 0;
                fread(&w, 1, 1, fp);
                fread(&h, 1, 1, fp);
                *width = (int)((unsigned char)w & 0xff);
                *height = (int)((unsigned char)h & 0xff);
            }
        }
        has_image_size = true;
    }
    if (fp != NULL)
        fclose(fp);
    return has_image_size;
}

